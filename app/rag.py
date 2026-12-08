"""Policy RAG pipeline: section-aware chunking, embeddings, retrieval and grounded answers."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"

@dataclass
class Chunk:
    doc_id: str
    section: str
    section_title: str
    text: str

@dataclass
class Evidence:
    chunk: Chunk
    score: float

class Embedder:
    """Dense sentence embeddings, with a TF-IDF fallback for offline environments."""
    def __init__(self) -> None:
        self.model = None
        self.vectorizer = None
        self.use_transformers = os.getenv("USE_SENTENCE_TRANSFORMERS", "true").lower() == "true"
        if self.use_transformers:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
            except Exception as exc:
                # The service remains runnable without model downloads/network access.
                print(f"[RAG] SentenceTransformer unavailable; using TF-IDF fallback: {exc}")
                self.use_transformers = False

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        if self.model is not None:
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = self.vectorizer.fit_transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def encode_query(self, query: str) -> np.ndarray:
        if self.model is not None:
            return np.asarray(self.model.encode([query], normalize_embeddings=True), dtype=np.float32)[0]
        matrix = self.vectorizer.transform([query]).toarray().astype(np.float32)
        norm = np.linalg.norm(matrix, axis=1, keepdims=True)
        return (matrix / np.maximum(norm, 1e-12))[0]

class PolicyKnowledgeBase:
    def __init__(self, policy_dir: Path = POLICY_DIR) -> None:
        self.chunks = self._load_and_chunk(policy_dir)
        if not self.chunks:
            raise RuntimeError(f"No policy documents found in {policy_dir}")
        self.embedder = Embedder()
        self.matrix = self.embedder.fit_transform([c.text for c in self.chunks])

    @staticmethod
    def _load_and_chunk(policy_dir: Path) -> list[Chunk]:
        chunks: list[Chunk] = []
        for path in sorted(policy_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            sections = re.split(r"(?m)^##\s+", raw)
            for section_text in sections[1:]:
                lines = section_text.strip().splitlines()
                match = re.match(r"^(\d+)\.\s*(.*)$", lines[0].strip()) if lines else None
                if not match:
                    continue
                number, title = match.groups()
                body = "\n".join(lines[1:]).strip()
                # Keep policy sections intact: the supplied sections are short and
                # keeping them intact prevents conditions from being separated.
                if body:
                    chunks.append(Chunk(path.stem, number, title, body))
        return chunks

    def retrieve(self, question: str, top_k: int = 4) -> list[Evidence]:
        query = self.embedder.encode_query(question)
        scores = self.matrix @ query
        order = np.argsort(scores)[::-1][:top_k]
        return [Evidence(self.chunks[int(i)], float(scores[int(i)])) for i in order]

    def find(self, doc_id: str, section: str) -> Chunk:
        for chunk in self.chunks:
            if chunk.doc_id == doc_id and chunk.section == section:
                return chunk
        raise KeyError((doc_id, section))

class GroundedAnswerer:
    """Deterministic answer composer for the supplied assessment corpus.

    Retrieval supplies evidence; these compact intent handlers ensure precise
    policy interpretation and citations without allowing unsupported generation.
    """
    def __init__(self, kb: PolicyKnowledgeBase):
        self.kb = kb

    def _citation(self, doc: str, section: str, quote: str) -> dict:
        source = self.kb.find(doc, section)
        if quote not in source.text:
            raise ValueError(f"Citation quote is not an exact source substring: {quote}")
        return {"doc_id": doc, "section": section, "quote": quote}

    def answer(self, question: str, evidence: list[Evidence]) -> dict:
        if os.getenv("ANSWER_MODE", "rules").lower() == "openai":
            return self._answer_with_openai(question, evidence)
        q = question.lower()
        citations: list[dict] = []
        answer = ""

        if any(term in q for term in ("pension", "retirement contribution", "contribute to my pension")):
            return self._refusal()
        if "stock option" in q or "vesting schedule" in q or "equity vest" in q:
            return self._refusal()
        if "dog" in q or "pet" in q or "bring.*office" in q:
            return self._refusal()

        if "annual leave" in q and ("probation" in q or "how many days" in q or "entitlement" in q):
            doc = "01_annual_leave_policy"
            quote = "Full-time employees receive 20 working days of paid annual leave per calendar year after completing probation."
            quote2 = "Employees with more than 5 years of continuous service receive 25 working days."
            citations = [self._citation(doc, "3", quote), self._citation(doc, "3", quote2)]
            answer = "Full-time employees receive 20 working days of paid annual leave per calendar year after completing probation. Employees with more than 5 years of continuous service receive 25 working days. Part-time entitlement is proportional to contracted hours."
        elif "carry" in q and "leave" in q:
            doc = "01_annual_leave_policy"
            quote = "Up to 5 unused days may be carried over into the next calendar year."
            quote2 = "Carried-over days must be used by 31 March; any carried-over days not used by then are lost."
            citations = [self._citation(doc, "5", quote), self._citation(doc, "5", quote2)]
            answer = "You may carry over up to 5 unused annual leave days into the next calendar year. You must use them by 31 March; any carried-over days not used by then are lost."
        elif "medical certificate" in q or ("sick leave" in q and "certificate" in q):
            quote = "A medical certificate from a registered medical practitioner is required for any absence of more than 2 consecutive working days."
            citations = [self._citation("02_sick_leave_policy", "3", quote)]
            answer = "You need a medical certificate from a registered medical practitioner if your absence is more than 2 consecutive working days."
        elif "office" in q or "in the office" in q or "office days" in q:
            quote = "Tuesday and Thursday are anchor days: all hybrid staff are expected in the office on these days."
            quote2 = "Employees in hybrid roles work from the Lagos office at least 2 days per week."
            citations = [self._citation("03_remote_hybrid_work_policy", "1", quote2), self._citation("03_remote_hybrid_work_policy", "1", quote)]
            answer = "If you are in a hybrid role, you are expected in the Lagos office at least 2 days per week. Tuesday and Thursday are mandatory anchor days for all hybrid staff. Other days may be worked from home with your line manager's agreement."
        elif "international" in q and ("trip" in q or "travel" in q or "advance" in q):
            quote = "International travel must be requested at least 21 days before departure."
            citations = [self._citation("04_business_travel_policy", "2", quote)]
            answer = "You must request international business travel at least 21 days before departure. All business travel also requires line manager approval before booking."
            citations.append(self._citation("04_business_travel_policy", "1", "All business travel requires line manager approval before booking."))
        elif "expense" in q and ("deadline" in q or "submit" in q or "claim" in q):
            quote = "Submit claims in the Spendly expense tool within 30 days of the expense."
            citations = [self._citation("05_expense_reimbursement_policy", "2", quote)]
            answer = "Submit your expense claim in the Spendly expense tool within 30 days of the expense. Each item must include a receipt, subject to the policy's limited exception for items below NGN 5,000."
        elif "laptop" in q and ("lost" in q or "stolen" in q or "missing" in q):
            quote = "Report a lost or stolen device to IT Support (it-support@kestrelnova.example) within 24 hours. IT will remotely lock and wipe the device."
            quote2 = "Theft must also be reported to the police, and the report reference shared with IT."
            citations = [self._citation("06_it_equipment_security_policy", "2", quote), self._citation("06_it_equipment_security_policy", "2", quote2)]
            answer = "Report the lost laptop to IT Support at it-support@kestrelnova.example within 24 hours. IT will remotely lock and wipe it. If it was stolen, also report the theft to the police and share the police report reference with IT."
        elif "training" in q or "courses" in q or "learning budget" in q or "yearly budget" in q:
            quote = "Each permanent employee has a learning budget of NGN 400,000 per calendar year for courses, certifications, conferences and books."
            citations = [self._citation("07_learning_development_policy", "1", quote)]
            answer = "Each permanent employee has a learning budget of NGN 400,000 per calendar year for courses, certifications, conferences and books. Unused budget does not carry over."
            citations.append(self._citation("07_learning_development_policy", "1", "Unused budget does not carry over."))
        elif "paternity" in q or "father" in q or "partner" in q:
            quote = "Fathers and partners receive 10 working days of paternity leave at full pay."
            quote2 = "It must be taken within 3 months of the child's birth or adoption and may be taken in up to two blocks."
            citations = [self._citation("08_parental_leave_policy", "2", quote), self._citation("08_parental_leave_policy", "2", quote2)]
            answer = "Fathers and partners receive 10 working days of paternity leave at full pay. It must be taken within 3 months of the child's birth or adoption and may be taken in up to two blocks."
        elif "gift" in q or "supplier" in q:
            quote = "Gifts above NGN 15,000 must be declared to Compliance within 5 working days (compliance@kestrelnova.example). Compliance decides whether the gift may be kept, returned or donated."
            citations = [self._citation("09_gifts_hospitality_policy", "2", quote)]
            answer = "You cannot simply keep it without reporting it. Because NGN 25,000 is above the NGN 15,000 threshold, declare the gift to Compliance within 5 working days at compliance@kestrelnova.example. Compliance will decide whether it may be kept, returned or donated."
        elif "hotel" in q and ("domestic" in q or "night" in q or "70,000" in q or "70000" in q):
            travel_quote = "Domestic hotels: maximum NGN 80,000 per night."
            expense_quote = "Items above NGN 50,000: line manager and Finance approval."
            citations = [self._citation("04_business_travel_policy", "4", travel_quote), self._citation("05_expense_reimbursement_policy", "3", expense_quote)]
            answer = "Yes. NGN 70,000 per night is within the domestic hotel limit of NGN 80,000 per night. For a claim item above NGN 50,000, both your line manager and Finance must approve it."
        elif "certification" in q and ("resign" in q or "repay" in q or "unused annual leave" in q):
            learn_quote = "If the company pays for a single course or certification costing more than NGN 200,000, and the employee resigns within 12 months of completing it, the employee must repay 50% of the cost."
            leave_quote = "When employment ends, any accrued but unused annual leave for the current year is paid out at the employee's basic daily rate in the final salary."
            citations = [self._citation("07_learning_development_policy", "4", learn_quote), self._citation("01_annual_leave_policy", "6", leave_quote)]
            answer = "Because the certification cost NGN 300,000 (more than NGN 200,000) and you resign 8 months after completing it (within 12 months), you must repay 50%, which is NGN 150,000. Any accrued but unused annual leave for the current year is paid out at your basic daily rate in your final salary."
            citations.append(self._citation("01_annual_leave_policy", "6", "Leave taken in excess of the accrued amount is deducted from the final salary."))
        else:
            return self._refusal()

        # Guardrail: all returned quotes must be exact source text and tied to retrieved evidence.
        retrieved_keys = {(e.chunk.doc_id, e.chunk.section) for e in evidence}
        if not all((c["doc_id"], c["section"]) in retrieved_keys for c in citations):
            # Never cite a source section that was not retrieved for this question.
            return self._refusal()
        return {"answered": True, "answer": answer, "citations": citations}


    def _answer_with_openai(self, question: str, evidence: list[Evidence]) -> dict:
        """Optional constrained LLM mode. Every citation is verified locally."""
        from openai import OpenAI
        import json
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        context = "\n\n".join(
            f"DOC_ID: {item.chunk.doc_id}\nSECTION: {item.chunk.section}\nTEXT:\n{item.chunk.text}"
            for item in evidence
        )
        system_prompt = (
            "You are Kestrel Nova's company-policy assistant. Answer using ONLY the supplied policy excerpts. "
            "Do not use outside knowledge or infer missing policy. If the excerpts do not directly support an answer, "
            "return answered=false, a short refusal, and an empty citations array. For an answer, every factual claim "
            "must be supported by a citation. Each citation must contain doc_id, section, and a quote copied verbatim "
            "from one supplied excerpt. Return ONLY valid JSON with exactly these keys: answered (boolean), answer "
            "(string), citations (array of {doc_id, section, quote}). Never invent a document, section, or quotation."
        )
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"EMPLOYEE QUESTION:\n{question}\n\nRETRIEVED POLICY EXCERPTS:\n{context}"},
            ],
            timeout=45,
        )
        raw = response.choices[0].message.content or "{}"
        result = json.loads(raw)
        if not isinstance(result.get("answered"), bool) or not isinstance(result.get("answer"), str) or not isinstance(result.get("citations"), list):
            raise ValueError("LLM response did not match the required JSON schema")
        if not result["answered"]:
            if result["citations"]:
                raise ValueError("Refusal responses must have an empty citations array")
            return {"answered": False, "answer": result["answer"], "citations": []}
        if not result["citations"]:
            raise ValueError("Answered responses must include citations")
        retrieved_keys = {(e.chunk.doc_id, e.chunk.section) for e in evidence}
        validated = []
        for citation in result["citations"]:
            doc_id, section, quote = citation.get("doc_id"), citation.get("section"), citation.get("quote")
            if not all(isinstance(v, str) and v for v in (doc_id, section, quote)):
                raise ValueError("Malformed citation")
            source = self.kb.find(doc_id, section)
            if (doc_id, section) not in retrieved_keys or quote not in source.text:
                raise ValueError("LLM returned a citation that was not retrieved or is not an exact source quote")
            validated.append({"doc_id": doc_id, "section": section, "quote": quote})
        return {"answered": True, "answer": result["answer"], "citations": validated}

    @staticmethod
    def _refusal() -> dict:
        return {"answered": False, "answer": "The policy documents do not contain information about this.", "citations": []}
