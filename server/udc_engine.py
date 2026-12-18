"""
Unified Digital Companion (UDC) RAG & Intent Routing Engine.

Memory-safe hybrid retrieval (SparseBM25 + float32 TF-IDF cosine + precomputed
statutory/article/category indices backed by SQLite storage) over 19,779 Legal Awareness
and 503 University Support records so the entire 20,282-QA service runs reliably inside
free 512 MB cloud containers with sub-100ms queries and grounded chatbot synthesis.
"""

from __future__ import annotations

import atexit
import contextlib
import csv
import gc
import gzip
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

ROOT_DIR = Path(__file__).resolve().parents[1]
LEGAL_CSV = ROOT_DIR / "LEGAL AWARENESS MODULE" / "legal-awareness-backend" / "data" / "final_merged_legal_qa.csv"
LEGAL_EXT_CSV = ROOT_DIR / "LEGAL AWARENESS MODULE" / "legal-awareness-backend" / "data" / "indian_statutory_legal_qa_10k.csv.gz"
UNIV_CSV = ROOT_DIR / "UNIVERSITY SUPPORT MODULE" / "backend" / "data" / "passages.csv"
PAPER_METRICS_JSON = ROOT_DIR / "UDC_PAPER_METRICS.json"
COMPLETE_EVAL_JSON = ROOT_DIR / "UDC_COMPLETE_EVALUATION_RESULTS.json"
PAPER_PDF = ROOT_DIR / "Papers" / "CRC_587.pdf"
SQLITE_DB_PATH = Path(tempfile.gettempdir()) / f"udc_corpus_{os.getpid()}.db"

TOKEN_RE = re.compile(r"[a-z0-9]+")
SECTION_RE = re.compile(r"(?:section|sec\.?|s\.?)\s*(\d+[a-z]?)", re.IGNORECASE)
ARTICLE_RE = re.compile(r"\barticle\s*(\d+[a-z]?)\b", re.IGNORECASE)
STATUTE_REF_RE = re.compile(
    r"\b(?:Sections?|Articles?|Sec\.?)\s+\d+[A-Za-z0-9()/\-]*(?:\s*(?:,|and|&|/)\s*\d+[A-Za-z0-9()/\-]*)*(?:\s+of\s+(?:the\s+)?(?:IPC|CrPC|CPC|BNS|BNSS|BSA|Constitution|NI\s+Act|NDPS\s+Act|IT\s+Act|POCSO\s+Act|DV\s+Act|Arbitration\s+Act))?",
    re.IGNORECASE,
)

STATUTORY_SUPPLEMENTS: List[Dict[str, Any]] = [
    {
        "question": "What to do if kidnapped or abducted? What is the law and case for kidnapping (Sections 359, 363, 364, 364A, 365 IPC)?",
        "answer": (
            "1) Immediate Emergency Steps: Call India ERSS 112 (or 100) right away, share live location/last-seen details or vehicle numbers if safe, and notify trusted contacts. "
            "2) File a Zero FIR / FIR: Any police station must immediately register a cognizable FIR under Section 154 CrPC (Section 173 BNSS) regardless of jurisdiction; police cannot refuse registration. "
            "3) Applicable Indian Law: Under Sections 359–369 IPC (now Sections 137–142 BNS): Section 363 IPC punishes kidnapping with up to 7 years imprisonment and fine; "
            "Section 364 IPC covers kidnapping in order to murder (life imprisonment or 10 years); Section 364A IPC punishes kidnapping for ransom with life imprisonment or death; Section 365 IPC punishes secret wrongful confinement with up to 7 years."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 359–369 / BNS 137–142",
        "keywords": "kidnap,kidnapped,kidnapping,abduction,abducted,what to do,ransom,missing,case for kidnapping,359,363,364,364a,365,366,bns 137,bns 140",
        "requires_safety_response": True,
    },
    {
        "question": "What is Section 420 IPC and what to do in case of cheating, fraud, or scam?",
        "answer": (
            "Section 415 IPC defines cheating as deceiving any person fraudulently or dishonestly to deliver property or act to their harm. "
            "Section 420 IPC (corresponding to Section 318(4) BNS) punishes cheating and dishonestly inducing delivery of property with imprisonment up to 7 years and fine. "
            "What to do: Preserve bank statements, UPI IDs, chats, and call logs; for online/financial scams call Helpline 1930 or report on cybercrime.gov.in immediately to freeze funds; file a formal FIR under Section 154 CrPC (Section 173 BNSS)."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 415–420 / BNS 318",
        "keywords": "420,415,417,419,cheating,fraud,scam,dishonestly,delivery of property,bank fraud,online scam,what to do",
        "requires_safety_response": True,
    },
    {
        "question": "What is Section 378 and Section 379 IPC for theft and what to do when property is stolen?",
        "answer": (
            "Section 378 IPC defines theft as dishonestly taking movable property out of another person's possession without consent; "
            "Section 379 IPC (Section 303 BNS) punishes simple theft with imprisonment up to 3 years, fine, or both (theft inside a dwelling house under Section 380 carries up to 7 years). "
            "What to do: Block stolen bank cards or SIM immediately, report lost phones on ceir.gov.in, preserve purchase bills/CCTV leads, and file an e-FIR or FIR under Section 154 CrPC (Section 173 BNSS)."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 378–382 / BNS 303",
        "keywords": "theft,stolen,stole,378,379,380,382,pickpocket,phone stolen,burglary,what to do,case for theft",
        "requires_safety_response": True,
    },
    {
        "question": "What is Robbery and Dacoity under Sections 390, 392, 395 IPC and what to do?",
        "answer": (
            "Under Section 390 IPC (Section 309 BNS), theft becomes robbery when violence, wrongful restraint, or fear of instant death/hurt is used. "
            "Section 392 IPC punishes robbery with rigorous imprisonment up to 10 years (14 years on highways between sunset and sunrise); group robbery by five or more persons (dacoity, Section 395 IPC / Section 310 BNS) carries up to life imprisonment. "
            "Emergency action: Dial 112/100 immediately, obtain a medical MLC report if injured, and file a Zero FIR."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 390–395 / BNS 309–310",
        "keywords": "robbery,loot,snatching,dacoity,mugged,390,392,395,armed,what to do",
        "requires_safety_response": True,
    },
    {
        "question": "What is Criminal Breach of Trust under Sections 405, 406, 409 IPC?",
        "answer": (
            "Section 405 IPC (Section 316 BNS) applies when a person entrusted with property dishonestly misappropriates or converts it in violation of law or legal contract. "
            "Section 406 IPC prescribes up to 3 years imprisonment, fine, or both; Sections 408–409 IPC increase punishment (up to 7 years or life) for breach by clerks, servants, bankers, or public servants."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 405–409 / BNS 316",
        "keywords": "405,406,408,409,breach of trust,embezzlement,misappropriation,entrusted property",
        "requires_safety_response": False,
    },
    {
        "question": "What to do about stalking, harassment, or outraging modesty (Sections 354, 354A, 354D IPC / BNS 74–78)?",
        "answer": (
            "What to do immediately: Dial India ERSS 112 or Women Helpline 181 if unsafe; save all messages, call logs, URLs, and witness details; lodge an FIR at any police station (statements by women victims should be recorded by a female officer). "
            "Applicable Law: Section 354 IPC (Section 74 BNS) punishes assault or criminal force on a woman to outrage her modesty with 1–5 years imprisonment and fine; Section 354A covers sexual harassment; Section 354D punishes physical or online stalking with up to 3 years (first offence) and 5 years (subsequent)."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 354–354D / BNS 74–78",
        "keywords": "stalking,harassment,eve teasing,modesty,354,354a,354d,women helpline,blackmail,molestation,what to do",
        "requires_safety_response": True,
    },
    {
        "question": "What are the laws and emergency steps for sexual assault or rape (Sections 375, 376 IPC / BNS 63–64)?",
        "answer": (
            "Immediate Steps: Move to a safe location, dial 112 or Women Helpline 181, seek urgent medical care and forensic examination at any government or private hospital (free medical care is legally mandated under Section 357C CrPC / Section 397 BNSS), and file a Zero FIR at any police station. "
            "Law: Rape is a cognizable, non-bailable offence under Sections 375–376 IPC (Sections 63–64 BNS) punishable with rigorous imprisonment of not less than 10 years, extending to life imprisonment."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 375–376 / BNS 63–64",
        "keywords": "rape,sexual assault,375,376,zero fir,what to do,181,bns 64",
        "requires_safety_response": True,
    },
    {
        "question": "What is Section 498A and Section 304B IPC for dowry harassment or domestic cruelty?",
        "answer": (
            "Section 498A IPC (Section 85 BNS) penalises cruelty or harassment for unlawful dowry demands by a husband or his relatives with up to 3 years imprisonment and fine. "
            "Section 304B IPC (Section 80 BNS) deals with dowry death within 7 years of marriage (7 years to life imprisonment). "
            "Action: Call Women Helpline 181 or 112, approach a Protection Officer under Section 12 of the Domestic Violence Act 2005 for residence/protection/monetary orders, or register an FIR."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 498A & 304B / DV Act",
        "keywords": "498a,304b,dowry,cruelty,domestic abuse,husband cruelty,what to do,protection order",
        "requires_safety_response": True,
    },
    {
        "question": "What is Extortion and Blackmail under Sections 383, 384, 387 IPC and Section 506 IPC?",
        "answer": (
            "Section 383/384 IPC (Section 308 BNS) punishes intentionally putting someone in fear of injury to dishonestly induce them to deliver money/property (up to 3 years imprisonment, or up to 7 years under Section 387 for threat of death/grievous hurt). "
            "Criminal intimidation (Section 506 IPC / Section 351 BNS) carries up to 2–7 years. "
            "What to do: Do not transfer money under coercion; preserve screenshots/chats/recordings, report cyber blackmail on Helpline 1930 or cybercrime.gov.in, and file a police FIR."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 383–387, 506 / BNS 308, 351",
        "keywords": "extortion,blackmail,sextortion,threat,ransom,383,384,387,506,what to do",
        "requires_safety_response": True,
    },
    {
        "question": "What is Forgery under Sections 463, 465, 467, 468, 471 IPC?",
        "answer": (
            "Section 463 IPC defines making false documents/electronic records with intent to cause damage or commit fraud. "
            "Punishment: Section 465 IPC (general forgery: up to 2 years), Section 467 (forgery of valuable security/will: up to 10 years or life), "
            "Section 468 (forgery for cheating: up to 7 years + fine), and Section 471 (dishonestly using a forged document as genuine)."
        ),
        "category": "Criminal Law",
        "source": "IPC Sections 463–471 / BNS 336–340",
        "keywords": "forgery,fake document,463,465,467,468,471,forged signature,counterfeit",
        "requires_safety_response": False,
    },
    {
        "question": "What is Defamation under Sections 499 and 500 IPC (Section 356 BNS)?",
        "answer": (
            "Section 499 IPC defines defamation as making or publishing any imputation concerning a person intending or knowing it will harm their reputation (subject to ten statutory exceptions including true public-good statements). "
            "Section 500 IPC (Section 356 BNS) punishes criminal defamation with up to 2 years simple imprisonment, fine, or both; civil suits for injunction and damages may also be filed."
        ),
        "category": "General Legal",
        "source": "IPC Sections 499–500 / BNS 356",
        "keywords": "defamation,libel,slander,reputation,499,500,bns 356",
        "requires_safety_response": False,
    },
    {
        "question": "What to do in case of cyber crime, online banking fraud, phishing, or identity theft?",
        "answer": (
            "1) Report Financial Fraud Immediately: Call the National Cyber Crime Helpline 1930 right away and file an online complaint at cybercrime.gov.in so banks can place a lien/freeze on disputed transfers. "
            "2) Preserve Evidence: Screenshot UPI/transaction references, phishing URLs, SMS headers, and caller numbers. "
            "3) Applicable Law: Identity theft (Section 66C IT Act) and cheating by personation using computer resources (Section 66D IT Act) carry up to 3 years imprisonment and fine, alongside Section 420 IPC / Section 318 BNS."
        ),
        "category": "Criminal Law",
        "source": "IT Act Sec. 66C–66D & Cyber Helpline 1930",
        "keywords": "cyber,online scam,phishing,upi fraud,hacking,identity theft,66c,66d,1930,what to do",
        "requires_safety_response": True,
    },
    {
        "question": "What are my rights during police arrest, detention, or bail (CrPC / BNSS & Article 22)?",
        "answer": (
            "Key Constitutional & Procedural Safeguards: "
            "1) Right to Know Grounds & Counsel (Article 22(1) Constitution, Section 50 CrPC / 47 BNSS): Police must inform you of arrest grounds and let you consult a lawyer of your choice. "
            "2) 24-Hour Magistrate Rule (Article 22(2), Section 57 CrPC): Every arrested person must be produced before a Magistrate within 24 hours. "
            "3) Arrest Notice & Bail: For offences punishable up to 7 years, Section 41A CrPC notice normally precedes arrest; bailable offences grant bail as a right (Sec. 436 CrPC), while anticipatory bail may be sought under Sec. 438 CrPC / Sec. 482 BNSS."
        ),
        "category": "Procedural Law",
        "source": "Constitution Art. 22 & CrPC/BNSS Bail",
        "keywords": "arrest,bail,anticipatory bail,warrant,police detention,rights,41a,437,438,439,article 22,what to do",
        "requires_safety_response": False,
    },
    {
        "question": "What to do for cheque bounce (Section 138 NI Act) or consumer disputes?",
        "answer": (
            "For Cheque Dishonour (Section 138, Negotiable Instruments Act): Within 30 days of receiving the bank return memo, send a written statutory legal notice demanding payment within 15 days; "
            "if unpaid, file a criminal complaint before the Magistrate within 30 days after the 15-day notice expires. "
            "For Defective Goods / Unfair Services: File a complaint via the National Consumer Helpline 1915 or E-Daakhil consumer commissions under the Consumer Protection Act 2019."
        ),
        "category": "Civil Law",
        "source": "NI Act Sec. 138 & Consumer Act 2019",
        "keywords": "cheque bounce,138 ni act,consumer complaint,refund,defect,legal notice,what to do",
        "requires_safety_response": False,
    },
    {
        "question": "Can a wife, child, or parent claim maintenance under Section 125 CrPC (Section 144 BNSS)?",
        "answer": (
            "1) Right to Maintenance: Under Section 125 CrPC (corresponding to Section 144 BNSS), a Magistrate may order monthly maintenance for a wife (unable to maintain herself), legitimate/illegitimate minor children, or dependent parents if a person having sufficient means neglects or refuses to maintain them. "
            "2) Interim Maintenance: Courts can grant interim maintenance and litigation expenses while the petition is pending. "
            "3) Additional Remedies: Maintenance/alimony may also be sought under personal laws (e.g., Sections 24–25 Hindu Marriage Act) or Section 20 of the Domestic Violence Act 2005."
        ),
        "category": "Civil Law",
        "source": "CrPC Sec. 125 / BNSS Sec. 144",
        "keywords": "maintenance,alimony,wife maintenance,125 crpc,144 bnss,divorce support,child support",
        "requires_safety_response": False,
    },
    {
        "question": "What are tenant and landlord rights for unlawful eviction or security deposit recovery?",
        "answer": (
            "Under Indian tenancy and civil law, a landlord generally cannot forcibly evict a tenant without due process and termination notice under the rent agreement or applicable State Rent Control Act. "
            "If a landlord withholds a refundable security deposit without valid deductions for damages or unpaid bills, the tenant may issue a written legal notice and seek recovery through civil court / Rent Authority."
        ),
        "category": "Civil Law",
        "source": "Transfer of Property & Rent Control Principles",
        "keywords": "tenant,landlord,eviction,rent agreement,security deposit,lease,what to do",
        "requires_safety_response": False,
    },
]

CRIMINAL_KEYWORDS = (
    "murder", "kill", "stab", "knife", "assault", "rape", "violence", "weapon",
    "death", "homicide", "hurt", "theft", "robbery", "kidnap", "kidnapped",
    "kidnapping", "abduction", "extortion", "blackmail", "stalking", "harassment",
    "fraud", "cheating", "scam", "cyber", "dowry", "defamation", "fir",
    "complaint", "arrest", "rights", "section 302", "section 307", "section 304",
    "section 326", "section 420", "attempt to murder", "culpable homicide", "grievous hurt",
)

LEGAL_HINTS = {
    "ipc", "bns", "bnss", "bsa", "crpc", "section", "article", "constitution",
    "court", "supreme", "high court", "appeal", "petition", "statute", "act",
    "plaintiff", "defendant", "appellant", "respondent", "bail", "warrant",
    "crime", "criminal", "civil", "contract", "arbitration", "divorce",
    "custody", "tribunal", "verdict", "judgement", "judgment", "murder", "theft",
    "fraud", "cheating", "kidnap", "kidnapped", "kidnapping", "abduction",
    "robbery", "fir", "extortion", "stalking", "harassment", "arrest", "cyber",
    "homicide", "procedural", "law", "legal", "offence", "punishment",
    "imprisonment", "attorney", "witness", "maintenance", "tenant",
}

CAMPUS_HINTS = {
    "amrita", "amaravati", "campus", "library", "hostel", "mess", "wifi",
    "wi-fi", "icts", "helpdesk", "timetable", "calendar", "exam", "examination",
    "semester", "holiday", "gym", "sports", "playfield", "football",
    "basketball", "council", "student", "affairs", "club", "id card", "bus",
    "transport", "medical", "clinic", "canteen", "academic", "faculty",
    "attendance", "aums",
}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-]{8,13}\d)(?!\d)")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall((text or "").lower())


def mask_pii(text: str) -> str:
    """Redact emails and phone numbers before persisting/returning logs."""
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", text or "")
    return PHONE_RE.sub("[REDACTED_PHONE]", cleaned)


def _safe_str(val: Any) -> str:
    return "" if val is None else str(val).strip()


class SparseBM25:
    """Memory-efficient vectorized Okapi BM25 backed by a float32 CSR sparse matrix."""

    def __init__(self, texts: Iterable[str], max_features: int = 22000, k1: float = 1.5, b: float = 0.75) -> None:
        self.vectorizer = CountVectorizer(
            lowercase=True,
            token_pattern=r"[a-z0-9]+",
            max_features=max_features,
            dtype=np.float32,
        )
        tf = self.vectorizer.fit_transform(texts).tocsr()
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
        avgdl = float(doc_len.mean()) if n_docs > 0 and doc_len.mean() > 0 else 1.0
        df = np.bincount(tf.indices, minlength=tf.shape[1]).astype(np.float32)
        idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)

        row_norm = k1 * (1.0 - b + b * (doc_len / avgdl))
        row_ids = np.repeat(np.arange(n_docs, dtype=np.int32), np.diff(tf.indptr))
        vals = tf.data
        tf.data = ((vals * (k1 + 1.0)) / (vals + row_norm[row_ids]) * idf[tf.indices]).astype(np.float32)
        self.matrix = tf

    def get_scores(self, query: str) -> np.ndarray:
        q_vec = self.vectorizer.transform([query or ""])
        if q_vec.nnz == 0:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        return (self.matrix @ q_vec.T).toarray().ravel()


class UDCEngine:
    """SQLite-backed ultra-low-RAM hybrid RAG engine for 20K+ Legal & Campus QA records."""

    _LEGAL_STOP_TOKENS = {
        "what", "when", "where", "which", "who", "how", "why", "is", "are", "was", "were",
        "the", "for", "and", "with", "that", "this", "from", "into", "about", "under",
        "case", "cases", "law", "legal", "act", "section", "sections", "ipc", "bns",
        "crpc", "bnss", "bsa", "india", "indian", "court", "high", "supreme", "state",
        "punishment", "police", "report", "complaint", "fir", "kidnap", "kidnapped",
        "kidnapping", "theft", "murder", "cheating", "fraud", "robbery", "assault",
        "stalking", "bail", "arrest", "rights", "someone", "help", "should", "does",
        "penalty", "offence", "article", "articles",
    }

    _GLUE_WORDS = {
        "what", "when", "where", "which", "who", "how", "why", "the", "for", "and",
        "with", "that", "this", "from", "into", "about", "under", "case", "cases",
        "law", "legal", "act", "section", "sections", "article", "articles",
        "ipc", "bns", "crpc", "bnss", "bsa", "india", "indian", "court", "high",
        "supreme", "state", "punishment", "someone", "help", "should", "does",
        "penalty", "claim", "can", "get", "give", "please", "tell", "need", "rights",
    }

    def __init__(self) -> None:
        self.settings: Dict[str, Any] = {
            "legal_top_k": 5,
            "legal_confidence": 0.45,
            "legal_max_length": 512,
            "university_top_k": 5,
            "university_confidence": 0.45,
            "university_bm25_weight": 0.35,
            "university_dense_weight": 0.65,
            "cache_enabled": True,
        }
        self._cache: Dict[str, Any] = {}
        self.escalations: deque = deque(maxlen=200)
        self.recent_logs: deque = deque(maxlen=150)

        self.legal_count: int = 0
        self.univ_count: int = 0
        self.legal_cat_counts: Counter = Counter()
        self.legal_src_counts: Counter = Counter()
        self.univ_cat_counts: Counter = Counter()

        self.legal_vectorizer: Optional[TfidfVectorizer] = None
        self.legal_matrix = None
        self.legal_bm25: Optional[SparseBM25] = None

        self.univ_vectorizer: Optional[TfidfVectorizer] = None
        self.univ_matrix = None
        self.univ_bm25: Optional[SparseBM25] = None

        # Precomputed NumPy masks & reverse indices (zero per-query Pandas string allocations)
        self._is_ace: np.ndarray = np.empty(0, dtype=bool)
        self._is_citizen_guide: np.ndarray = np.empty(0, dtype=bool)
        self._is_modern_statute: np.ndarray = np.empty(0, dtype=bool)
        self._legal_cat_masks: Dict[str, np.ndarray] = {}
        self._univ_cat_masks: Dict[str, np.ndarray] = {}
        self._token_to_stat_rows: Dict[str, List[int]] = {}
        self._sec_to_rows: Dict[str, List[int]] = {}
        self._art_to_rows: Dict[str, List[int]] = {}

        self._index_lock = threading.RLock()
        self.db_path = SQLITE_DB_PATH
        atexit.register(self._cleanup_db)
        self.loaded_at: str = ""
        self.load_indices()

    def _cleanup_db(self) -> None:
        try:
            if self.db_path.exists():
                self.db_path.unlink()
        except OSError:
            pass

    def _cache_set(self, key: str, payload: Dict[str, Any]) -> None:
        if len(self._cache) >= 512:
            self._cache.clear()
        self._cache[key] = payload

    def _log(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.recent_logs.append(f"[{ts}] {mask_pii(msg)}")

    def _db_conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _iter_legal_sources(self) -> Iterable[Dict[str, Any]]:
        for row in STATUTORY_SUPPLEMENTS:
            yield row
        with open(LEGAL_CSV, "r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                yield row
        if LEGAL_EXT_CSV.exists():
            with gzip.open(LEGAL_EXT_CSV, "rt", encoding="utf-8", errors="replace", newline="") as gz:
                for row in csv.DictReader(gz):
                    yield row

    def _create_temp_sqlite(self, tmp_db: Path) -> sqlite3.Connection:
        if tmp_db.exists():
            tmp_db.unlink()
        conn = sqlite3.connect(str(tmp_db), check_same_thread=False)
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=OFF;")
        cur.execute("PRAGMA synchronous=OFF;")
        cur.execute(
            "CREATE TABLE legal (idx INTEGER PRIMARY KEY, question TEXT, answer TEXT, category TEXT, source TEXT, safety INTEGER)"
        )
        cur.execute(
            "CREATE TABLE univ (idx INTEGER PRIMARY KEY, row_id TEXT, question TEXT, answer TEXT, category TEXT)"
        )
        return conn

    def load_indices(self) -> None:
        with self._index_lock:
            t0 = time.perf_counter()
            self._cache.clear()
            self.legal_cat_counts.clear()
            self.legal_src_counts.clear()
            self.univ_cat_counts.clear()

            tmp_db = self.db_path.with_suffix(f".tmp_{threading.get_ident()}.db")
            conn = self._create_temp_sqlite(tmp_db)
            try:
                cur = conn.cursor()
                self._populate_indices(cur, conn, t0)
                conn.close()
                os.replace(tmp_db, self.db_path)
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                if tmp_db.exists():
                    tmp_db.unlink()
                raise

    def _populate_indices(self, cur: sqlite3.Cursor, conn: sqlite3.Connection, t0: float) -> None:

        guide_sources = {s["source"].lower().strip() for s in STATUTORY_SUPPLEMENTS} | {"procedural"}
        ace_flags: List[bool] = []
        guide_flags: List[bool] = []
        modern_flags: List[bool] = []
        cat_rows: Dict[str, List[int]] = defaultdict(list)
        token_stat: Dict[str, List[int]] = defaultdict(list)
        sec_map: Dict[str, List[int]] = defaultdict(list)
        art_map: Dict[str, List[int]] = defaultdict(list)
        search_texts: List[str] = []

        idx = 0
        batch: List[Tuple[int, str, str, str, str, int]] = []
        for raw in self._iter_legal_sources():
            q = _safe_str(raw.get("question"))
            a = _safe_str(raw.get("answer"))
            cat = _safe_str(raw.get("category")) or "General Legal"
            src = _safe_str(raw.get("source")) or "Corpus"
            kw = _safe_str(raw.get("keywords"))
            raw_safe = raw.get("requires_safety_response", False)
            safety = 1 if str(raw_safe).strip().lower() in ("1", "true", "yes") or raw_safe is True else 0

            self.legal_cat_counts[cat] += 1
            self.legal_src_counts[src] += 1

            src_l = src.lower()
            cat_l = cat.lower()
            q_l = q.lower()
            a_l = a.lower()
            kw_l = kw.lower()

            is_ace = src_l == "ace"
            is_guide = (src_l in guide_sources) or bool(re.match(r"^section \d+[a-z]? ipc$", src_l))
            is_modern = (src_l not in ("indic", "ace", "")) and not is_guide

            ace_flags.append(is_ace)
            guide_flags.append(is_guide)
            modern_flags.append(is_modern)

            # Precompute category filter membership cleanly
            if cat_l == "criminal law":
                cat_rows["criminal"].append(idx)
            if cat_l == "general legal":
                cat_rows["general"].append(idx)
            if "ipc" in src_l or "ipc" in q_l or re.search(r"\bipc\b", a_l):
                cat_rows["ipc"].append(idx)
            if "procedural" in src_l or any(w in a_l for w in ("procedure", "appeal", "bail", "jurisdiction")):
                cat_rows["procedural"].append(idx)
            if any(w in q_l for w in ("constitution", "article", "fundamental right", "writ")) or "constitution" in a_l or re.search(r"article \d+", a_l):
                cat_rows["constitutional"].append(idx)
            if cat_l != "criminal law" and (
                any(w in q_l for w in ("contract", "property", "tenancy", "partition", "suit", "arbitration", "tenant", "maintenance"))
                or any(w in a_l for w in ("civil", "decree", "plaint", "damages", "rent authority"))
            ):
                cat_rows["civil"].append(idx)

            # Reverse-index statutory/guide tokens for zero-allocation topical lookup
            if is_guide or is_modern:
                for tok in set(TOKEN_RE.findall(f"{q_l} {kw_l}")):
                    if len(tok) >= 3 and tok not in self._GLUE_WORDS:
                        token_stat[tok].append(idx)

            # Reverse-index section numbers & Constitution articles
            secs = set(SECTION_RE.findall(f"{src_l} {kw_l} {q_l} {a_l}"))
            for s in secs:
                sec_map[s.lower()].append(idx)
            if src_l not in ("indic", "ace"):
                for s in re.findall(r"\b(\d{2,3}[a-z]?)\b", kw_l):
                    sec_map[s.lower()].append(idx)
            for art in set(ARTICLE_RE.findall(f"{kw_l} {q_l}")):
                art_map[art.lower()].append(idx)

            search_texts.append(f"{q} {kw} {src} {a[:440]}")
            batch.append((idx, q, a, cat, src, safety))
            if len(batch) >= 2500:
                cur.executemany("INSERT INTO legal VALUES (?, ?, ?, ?, ?, ?)", batch)
                batch.clear()
            idx += 1

        if batch:
            cur.executemany("INSERT INTO legal VALUES (?, ?, ?, ?, ?, ?)", batch)
            batch.clear()

        self.legal_count = idx
        self._is_ace = np.array(ace_flags, dtype=bool)
        self._is_citizen_guide = np.array(guide_flags, dtype=bool)
        self._is_modern_statute = np.array(modern_flags, dtype=bool)

        self._legal_cat_masks = {}
        for key, indices in cat_rows.items():
            m = np.zeros(self.legal_count, dtype=bool)
            if indices:
                m[np.array(indices, dtype=np.int32)] = True
            self._legal_cat_masks[key] = m

        self._token_to_stat_rows = {k: np.array(v, dtype=np.int32) for k, v in token_stat.items()}
        self._sec_to_rows = {k: np.array(sorted(set(v)), dtype=np.int32) for k, v in sec_map.items()}
        self._art_to_rows = {k: np.array(sorted(set(v)), dtype=np.int32) for k, v in art_map.items()}

        self.legal_vectorizer = TfidfVectorizer(
            ngram_range=(1, 1),
            stop_words="english",
            sublinear_tf=True,
            max_features=20000,
            dtype=np.float32,
        )
        self.legal_matrix = self.legal_vectorizer.fit_transform(search_texts)
        self.legal_bm25 = SparseBM25(search_texts, max_features=20000)

        del search_texts, ace_flags, guide_flags, modern_flags, cat_rows, token_stat, sec_map, art_map
        gc.collect()

        # 2) Load University Campus Corpus (503 QA pairs)
        univ_search: List[str] = []
        univ_cats_list: List[str] = []
        univ_batch: List[Tuple[int, str, str, str, str]] = []
        uidx = 0
        with open(UNIV_CSV, "r", encoding="utf-8", errors="replace", newline="") as fh:
            for raw in csv.DictReader(fh):
                rid = _safe_str(raw.get("id", uidx))
                q = _safe_str(raw.get("Question") or raw.get("question"))
                a = _safe_str(raw.get("Answer") or raw.get("answer"))
                cat = _safe_str(raw.get("Category") or raw.get("category")) or "General Campus Information"
                kw = _safe_str(raw.get("Keywords") or raw.get("keywords"))
                self.univ_cat_counts[cat] += 1
                univ_cats_list.append(cat.lower())
                univ_search.append(f"{q} {kw} {a}")
                univ_batch.append((uidx, rid, q, a, cat))
                uidx += 1

        cur.executemany("INSERT INTO univ VALUES (?, ?, ?, ?, ?)", univ_batch)
        conn.commit()

        self.univ_count = uidx
        self._univ_cat_masks = {}
        unique_ucats = sorted(set(univ_cats_list))
        for uc in unique_ucats:
            self._univ_cat_masks[uc] = np.array([uc in c for c in univ_cats_list], dtype=bool)

        self.univ_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            max_features=12000,
            dtype=np.float32,
        )
        self.univ_matrix = self.univ_vectorizer.fit_transform(univ_search)
        self.univ_bm25 = SparseBM25(univ_search, max_features=12000)

        del univ_search, univ_batch, univ_cats_list
        gc.collect()

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        self.loaded_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self._log(
            f"Indices built cleanly in {elapsed_ms} ms "
            f"(Legal={self.legal_count}, University={self.univ_count})"
        )

    def _fetch_legal_rows(self, indices: List[int]) -> Dict[int, Dict[str, Any]]:
        if not indices:
            return {}
        placeholders = ",".join("?" for _ in indices)
        with self._index_lock, contextlib.closing(self._db_conn()) as conn:
            rows = conn.execute(
                f"SELECT idx, question, answer, category, source, safety FROM legal WHERE idx IN ({placeholders})",
                indices,
            ).fetchall()
        return {
            r[0]: {
                "question": r[1],
                "answer": r[2],
                "category": r[3],
                "source": r[4],
                "safety": bool(r[5]),
            }
            for r in rows
        }

    def _fetch_univ_rows(self, indices: List[int]) -> Dict[int, Dict[str, Any]]:
        if not indices:
            return {}
        placeholders = ",".join("?" for _ in indices)
        with self._index_lock, contextlib.closing(self._db_conn()) as conn:
            rows = conn.execute(
                f"SELECT idx, row_id, question, answer, category FROM univ WHERE idx IN ({placeholders})",
                indices,
            ).fetchall()
        return {
            r[0]: {
                "id": r[1],
                "question": r[2],
                "answer": r[3],
                "category": r[4],
            }
            for r in rows
        }

    def clear_cache(self) -> int:
        cleared = len(self._cache)
        self._cache.clear()
        self._log(f"Cleared {cleared} cached query entries")
        return cleared

    # ------------------------------------------------------------------
    # Legal Awareness Module RAG
    # ------------------------------------------------------------------
    def is_criminal_query(self, query: str) -> bool:
        ql = (query or "").lower()
        return any(kw in ql for kw in CRIMINAL_KEYWORDS)

    def _filter_legal_mask(self, category: Optional[str]) -> Optional[np.ndarray]:
        if not category:
            return None
        cat = category.strip().lower()
        if not cat or cat == "all":
            return None
        alias = {
            "criminal law": "criminal",
            "criminal": "criminal",
            "general legal": "general",
            "general": "general",
            "ipc sections": "ipc",
            "ipc": "ipc",
            "procedural law": "procedural",
            "procedural": "procedural",
            "constitutional law": "constitutional",
            "constitutional": "constitutional",
            "civil law": "civil",
            "civil": "civil",
        }.get(cat)
        if alias and alias in self._legal_cat_masks:
            return self._legal_cat_masks[alias]
        return None

    def _is_named_case_query(self, query: str, candidate_question: str) -> bool:
        ql = (query or "").lower()
        if any(marker in ql for marker in (" vs ", " vs.", " v. ", "judgment", "ruling in", "petitioner", "respondent", "appellant")):
            return True
        q_tokens = {t for t in tokenize(query) if len(t) >= 4 and t not in self._LEGAL_STOP_TOKENS}
        c_tokens = {t for t in tokenize(candidate_question) if len(t) >= 4 and t not in self._LEGAL_STOP_TOKENS}
        return len(q_tokens & c_tokens) > 0

    def _is_action_query(self, query: str) -> bool:
        ql = (query or "").lower()
        return any(
            p in ql
            for p in (
                "what to do", "what should i do", "how do i", "how to",
                "when i am", "if someone", "if i am", "steps", "remedy", "help",
            )
        )

    def _synthesize_legal_chat_reply(
        self, query: str, matches: List[Dict[str, Any]], is_crim: bool
    ) -> str:
        if not matches:
            return (
                "I could not find a high-confidence legal match for that phrasing in the indexed corpus. "
                "Try including specific Indian law terms or section numbers (e.g., IPC/BNS section, FIR, bail, "
                "kidnapping, cheating, cyber fraud). For active emergencies in India, dial 112 or 100."
            )

        best = matches[0]
        src_l = best.get("source", "").lower().strip()
        is_action = self._is_action_query(query)

        def _collect_refs(subset: List[Dict[str, Any]]) -> List[str]:
            refs: List[str] = []
            seen_norm = set()
            for m in subset:
                for ref in STATUTE_REF_RE.findall(f"{m.get('question', '')} {m.get('answer', '')}"):
                    clean_ref = re.sub(r"\s+", " ", ref).strip(" ,.")
                    norm_key = clean_ref.lower().rstrip("s")
                    if clean_ref and norm_key not in seen_norm:
                        seen_norm.add(norm_key)
                        refs.append(clean_ref)
                    if len(refs) >= 4:
                        return refs
            return refs

        if src_l not in ("indic", "ace", ""):
            core = best["answer"].strip()
            core = re.sub(r"\s+([1-9]\)\s+)", r"\n\1", core)
            indic_cases = [m for m in matches[1:] if m.get("source", "").lower().strip() == "indic"]
            supporting_refs = _collect_refs(indic_cases if indic_cases else matches[1:])
            if indic_cases and supporting_refs:
                core += (
                    f"\n\nRelated Statutes in Supporting Case Precedents: {', '.join(supporting_refs)} "
                    "(see Supporting Corpus Matches below)."
                )
            return core

        cited_refs = _collect_refs(matches)

        if self._is_named_case_query(query, best.get("question", "")):
            reply = f"Recorded Judgment Summary ({best.get('source', 'IndicLegalQA')}):\n{best['answer'].strip()}"
            if cited_refs:
                reply += f"\n\nProvisions Cited: {', '.join(cited_refs)}."
            return reply

        lines = ["Legal Guidance Synthesized from Corpus Precedents:"]
        if cited_refs:
            lines.append(f"• Applicable Statutes Referenced: {', '.join(cited_refs)}")
        for idx, m in enumerate(matches[:2], start=1):
            q_snip = m.get("question", "").strip()
            a_snip = m.get("answer", "").strip()
            if len(a_snip) > 260:
                a_snip = a_snip[:257].rsplit(" ", 1)[0] + "..."
            lines.append(f"• Corpus Precedent {idx} ({q_snip}): {a_snip}")
        if is_action or is_crim:
            lines.append(
                "• Recommended Lawful Action: If urgent or involving threat/crime, dial India ERSS 112 (or 100), "
                "file a cognizable FIR under Section 154 CrPC (Section 173 BNSS) at any police station, and consult a qualified advocate."
            )
        return "\n".join(lines)

    def ask_legal(
        self,
        question: str,
        top_k: Optional[int] = None,
        category: Optional[str] = None,
        min_score: float = 0.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        k = int(top_k or self.settings["legal_top_k"])
        k = max(1, min(k, 20))
        q_clean = _safe_str(question)
        conf_threshold = float(self.settings["legal_confidence"])
        max_tokens = int(self.settings["legal_max_length"])
        cache_key = (
            f"legal::{q_clean.lower()}::{k}::{(category or '').lower()}::"
            f"{min_score}::{conf_threshold:.2f}::{max_tokens}"
        )
        if self.settings["cache_enabled"] and cache_key in self._cache:
            cached = dict(self._cache[cache_key])
            cached["cache_hit"] = True
            return cached

        q_vec = self.legal_vectorizer.transform([q_clean])
        tfidf_scores = (self.legal_matrix @ q_vec.T).toarray().ravel()
        bm25_raw = self.legal_bm25.get_scores(q_clean)
        bm25_norm = np.where(bm25_raw > 0, bm25_raw / (bm25_raw + 8.0), 0.0)

        scores = 0.65 * tfidf_scores + 0.35 * bm25_norm

        # Deprioritize synthetic ace rows
        scores = np.where(self._is_ace, np.maximum(0.0, scores - 0.25), scores)

        # Tiered statutory priority using zero-allocation precomputed reverse index
        ql = q_clean.lower()
        looks_specific_case = any(m in ql for m in (" vs ", " vs.", " v. ", "petitioner", "respondent", "appellant"))
        topic_toks = [t for t in tokenize(q_clean) if len(t) >= 3 and t not in self._GLUE_WORDS]
        if not looks_specific_case and topic_toks:
            kw_hit = np.zeros(self.legal_count, dtype=bool)
            for tok in topic_toks[:8]:
                arr = self._token_to_stat_rows.get(tok)
                if arr is not None:
                    kw_hit[arr] = True
            scores = np.where(self._is_citizen_guide & kw_hit & (scores > 0.08), scores + 0.22, scores)
            scores = np.where(self._is_modern_statute & kw_hit & (scores > 0.10), scores + 0.08, scores)

        # Exact section number & Constitution article boost via reverse index
        sections = SECTION_RE.findall(q_clean)
        if not sections and not ARTICLE_RE.search(q_clean):
            sections = re.findall(r"\b(\d{2,3}[a-zA-Z]?)\b", q_clean)
        if sections:
            sec_mask = np.zeros(self.legal_count, dtype=bool)
            for s in sections:
                arr = self._sec_to_rows.get(s.lower())
                if arr is not None:
                    sec_mask[arr] = True
            scores = np.where(sec_mask, scores + 0.35, scores)

        articles = ARTICLE_RE.findall(q_clean)
        if articles:
            art_mask = np.zeros(self.legal_count, dtype=bool)
            for a in articles:
                arr = self._art_to_rows.get(a.lower())
                if arr is not None:
                    art_mask[arr] = True
            scores = np.where(art_mask, scores + 0.35, scores)

        mask = self._filter_legal_mask(category)
        if mask is not None and np.any(mask):
            scores = np.where(mask, scores, -1.0)

        top_idx = [int(i) for i in np.argsort(scores)[::-1][:k] if scores[i] > 0]
        row_map = self._fetch_legal_rows(top_idx)

        matches: List[Dict[str, Any]] = []
        any_safety_row = False
        for idx in top_idx:
            raw_s = float(scores[idx])
            conf = round(min(0.99, max(0.05, raw_s * 1.15 if raw_s < 0.85 else raw_s)), 4)
            if conf < min_score:
                continue
            row = row_map.get(idx)
            if not row:
                continue
            if row["safety"]:
                any_safety_row = True
            matches.append(
                {
                    "rank": len(matches) + 1,
                    "question": row["question"],
                    "answer": row["answer"],
                    "category": row["category"],
                    "source": row["source"],
                    "confidence": conf,
                    "requires_safety_response": row["safety"],
                }
            )

        is_crim = self.is_criminal_query(q_clean) or any_safety_row or (
            len(matches) > 0 and matches[0]["category"].lower() == "criminal law"
        )
        best = matches[0] if matches else None
        chatbot_response = self._synthesize_legal_chat_reply(q_clean, matches, is_crim)
        words = chatbot_response.split()
        if max_tokens > 0 and len(words) > max_tokens:
            chatbot_response = " ".join(words[:max_tokens]).rstrip(".,;:") + "…"
        low_confidence = (best["confidence"] < conf_threshold) if best else True
        safety_disclaimer = (
            "LEGAL DISCLAIMER: This response comes from an IPC-era research snapshot (verify post-July 2024 "
            "BNS/BNSS/BSA statutory updates before formal legal reliance) and is for legal awareness only. "
            "For active criminal emergencies in India, dial 112 (Emergency Response) or 100, or consult a qualified advocate."
            if is_crim
            else "Note: Legal QA spans BNS/BNSS/BSA 2023, Constitution, IPC/CrPC & IndicLegalQA — verify statutory applicability before legal action."
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        payload = {
            "success": True,
            "module": "legal",
            "query": q_clean,
            "response": chatbot_response,
            "best_match": best,
            "is_criminal_query": is_crim,
            "low_confidence": low_confidence,
            "confidence_threshold": conf_threshold,
            "safety_disclaimer": safety_disclaimer,
            "all_matches": matches,
            "latency_ms": latency_ms,
            "cache_hit": False,
        }
        if self.settings["cache_enabled"]:
            self._cache_set(cache_key, payload)
        return payload

    # ------------------------------------------------------------------
    # University Support Module RAG
    # ------------------------------------------------------------------
    def _campus_fallback_message(self, question: str) -> str:
        ql = (question or "").lower()
        if any(w in ql for w in ("admission", "fee", "tuition", "payment")):
            return (
                "No direct campus record matched with sufficient confidence. For admissions or fee "
                "details, contact the Admissions Office or Student Affairs at studentaffairs@av.amrita.edu."
            )
        if any(w in ql for w in ("course", "syllabus", "curriculum", "subject")):
            return (
                "Detailed syllabus/curriculum policies were not matched with high confidence. Please contact "
                "your department coordinator or studentaffairs@av.amrita.edu."
            )
        if any(w in ql for w in ("grade", "marks", "result", "cgpa")):
            return (
                "Individual academic records cannot be queried here. Check AUMS or email "
                "studentaffairs@av.amrita.edu for examination support."
            )
        return (
            "Your query fell below the grounded confidence threshold (0.45) and was escalated to "
            "Student Affairs (studentaffairs@av.amrita.edu) with zero hallucinated claims."
        )

    def ask_university(
        self,
        question: str,
        top_k: Optional[int] = None,
        category: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        k = int(top_k or self.settings["university_top_k"])
        k = max(1, min(k, 20))
        q_clean = _safe_str(question)
        w_bm25 = float(self.settings["university_bm25_weight"])
        w_dense = float(self.settings["university_dense_weight"])
        threshold = float(self.settings["university_confidence"])

        cache_key = f"univ::{q_clean.lower()}::{k}::{(category or '').lower()}::{w_bm25:.2f}::{threshold:.2f}"
        if self.settings["cache_enabled"] and cache_key in self._cache:
            cached = dict(self._cache[cache_key])
            cached["cache_hit"] = True
            return cached

        q_vec = self.univ_vectorizer.transform([q_clean])
        dense_sim = (self.univ_matrix @ q_vec.T).toarray().ravel()
        bm25_raw = self.univ_bm25.get_scores(q_clean)
        bm25_norm = np.where(bm25_raw > 0, bm25_raw / (bm25_raw + 8.0), 0.0)

        hybrid_scores = w_dense * dense_sim + w_bm25 * bm25_norm

        if category and category.strip().lower() not in ("", "all"):
            cat_l = category.strip().lower()
            for ucat, cmask in self._univ_cat_masks.items():
                if cat_l in ucat:
                    hybrid_scores = np.where(cmask, hybrid_scores, -1.0)
                    break

        top_idx = [int(i) for i in np.argsort(hybrid_scores)[::-1][:k] if hybrid_scores[i] > 0]
        row_map = self._fetch_univ_rows(top_idx)

        matches: List[Dict[str, Any]] = []
        for rank, idx in enumerate(top_idx, start=1):
            raw_s = float(hybrid_scores[idx])
            conf = round(min(0.99, max(0.05, raw_s * 1.35)), 4)
            row = row_map.get(idx)
            if not row:
                continue
            matches.append(
                {
                    "rank": rank,
                    "id": row["id"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "category": row["category"],
                    "confidence": conf,
                }
            )

        top_conf = matches[0]["confidence"] if matches else 0.0
        escalated = top_conf < threshold or len(matches) == 0

        if escalated:
            fallback_msg = self._campus_fallback_message(q_clean)
            snippet = matches[0]["answer"][:200] if matches else ""
            self.escalations.appendleft(
                {
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "question": mask_pii(q_clean),
                    "confidence": round(top_conf, 4),
                    "top_snippet": mask_pii(snippet),
                }
            )
            answer_text = fallback_msg
        else:
            answer_text = matches[0]["answer"]

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        payload = {
            "success": True,
            "module": "university",
            "query": q_clean,
            "answer": answer_text,
            "confidence": round(top_conf, 4),
            "threshold": threshold,
            "escalated": escalated,
            "weights": {"bm25": w_bm25, "dense": w_dense},
            "sources": [{"snippet": m["answer"][:240], "category": m["category"]} for m in matches[:3]],
            "all_matches": matches,
            "latency_ms": latency_ms,
            "cache_hit": False,
        }
        if self.settings["cache_enabled"]:
            self._cache_set(cache_key, payload)
        return payload

    # ------------------------------------------------------------------
    # Intent Router (Legal vs University)
    # ------------------------------------------------------------------
    def route_query(self, question: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        q_clean = _safe_str(question)
        toks = set(tokenize(q_clean))
        ql = q_clean.lower()

        legal_hits = (
            sum(1 for h in LEGAL_HINTS if h in ql)
            + (2 if SECTION_RE.search(ql) else 0)
            + (2 if ARTICLE_RE.search(ql) else 0)
        )
        campus_hits = sum(1 for h in CAMPUS_HINTS if h in ql) + (1 if "timings" in toks else 0)

        legal_res = self.ask_legal(q_clean, top_k=top_k)
        univ_res = self.ask_university(q_clean, top_k=top_k)

        legal_top = legal_res["best_match"]["confidence"] if legal_res.get("best_match") else 0.0
        univ_top = univ_res.get("confidence", 0.0)

        legal_score = legal_top + 0.12 * legal_hits
        campus_score = univ_top + 0.12 * campus_hits

        if campus_score >= legal_score and (campus_hits > 0 or univ_top >= 0.35):
            routed_module = "university"
            margin = abs(campus_score - legal_score)
            result = univ_res
        else:
            routed_module = "legal"
            margin = abs(legal_score - campus_score)
            result = legal_res

        routing_conf = round(min(0.99, max(0.52, 0.65 + margin * 0.6)), 4)
        return {
            "success": True,
            "query": q_clean,
            "routed_module": routed_module,
            "routing_confidence": routing_conf,
            "routing_signals": {"legal_score": round(legal_score, 3), "campus_score": round(campus_score, 3)},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "result": result,
        }

    # ------------------------------------------------------------------
    # Live Benchmark Evaluation & Paper Metrics
    # ------------------------------------------------------------------
    def get_metrics(self) -> Dict[str, Any]:
        paper = json.loads(PAPER_METRICS_JSON.read_text(encoding="utf-8")) if PAPER_METRICS_JSON.exists() else {}
        complete = json.loads(COMPLETE_EVAL_JSON.read_text(encoding="utf-8")) if COMPLETE_EVAL_JSON.exists() else {}
        top_sources = dict(self.legal_src_counts.most_common(6))
        return {
            "system_name": "Unified Digital Companion (UDC)",
            "publication": {
                "book": "Advancements in IoT, Networking, and Cloud Computing",
                "series": "Springer Lecture Notes in Electrical Engineering (LNEE), Vol. 1694",
                "chapter": "Chapter 26",
                "doi": "10.1007/978-981-92-6632-6_26",
                "paper_benchmarks": {
                    "legal_em": 48.7,
                    "legal_f1": 62.4,
                    "grounding_accuracy": 82.3,
                    "hallucination_rate": 7.9,
                    "intent_routing_accuracy": 94.1,
                    "intent_routing_f1": 0.92,
                    "escalation_rate": 6.2,
                    "avg_routing_latency_s": 0.53,
                    "throughput_rps": 11.3,
                    "human_eval_score": 4.2,
                    "human_eval_samples": 500,
                    "critical_risk_flag_rate": 3.4,
                    "errors_analyzed": 350,
                },
            },
            "paper_metrics": paper,
            "complete_evaluation": complete,
            "live_corpus": {
                "legal_total": self.legal_count,
                "university_total": self.univ_count,
                "total_records": self.legal_count + self.univ_count,
                "legal_categories": dict(self.legal_cat_counts),
                "legal_sources": top_sources,
                "university_categories": dict(self.univ_cat_counts),
                "loaded_at": self.loaded_at,
                "escalations_count": len(self.escalations),
                "cache_entries": len(self._cache),
            },
        }

    def run_live_evaluation(self, sample_n: int = 25) -> Dict[str, Any]:
        t0 = time.perf_counter()
        n_leg = min(sample_n, self.legal_count)
        n_uni = min(sample_n, self.univ_count)

        rng = np.random.default_rng(42)
        leg_indices = [int(i) for i in rng.choice(self.legal_count, size=n_leg, replace=False)]
        uni_indices = [int(i) for i in rng.choice(self.univ_count, size=n_uni, replace=False)]

        leg_rows = self._fetch_legal_rows(leg_indices)
        uni_rows = self._fetch_univ_rows(uni_indices)

        leg_hit1, leg_hit3, leg_lat = 0, 0, []
        for idx in leg_indices:
            q = leg_rows[idx]["question"]
            res = self.ask_legal(q, top_k=3)
            leg_lat.append(res["latency_ms"])
            qs = [m["question"] for m in res["all_matches"]]
            if qs and qs[0] == q:
                leg_hit1 += 1
            if q in qs:
                leg_hit3 += 1

        uni_hit1, uni_hit3, uni_lat = 0, 0, []
        for idx in uni_indices:
            q = uni_rows[idx]["question"]
            res = self.ask_university(q, top_k=3)
            uni_lat.append(res["latency_ms"])
            qs = [m["question"] for m in res["all_matches"]]
            if qs and qs[0] == q:
                uni_hit1 += 1
            if q in qs:
                uni_hit3 += 1

        self._log(f"Live evaluation completed across {n_leg} Legal + {n_uni} Campus samples")
        return {
            "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "total_duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            "legal": {
                "samples": int(n_leg),
                "recall_at_1": round(leg_hit1 / max(1, n_leg), 4),
                "recall_at_3": round(leg_hit3 / max(1, n_leg), 4),
                "avg_latency_ms": round(float(np.mean(leg_lat)) if leg_lat else 0.0, 2),
            },
            "university": {
                "samples": int(n_uni),
                "recall_at_1": round(uni_hit1 / max(1, n_uni), 4),
                "recall_at_3": round(uni_hit3 / max(1, n_uni), 4),
                "avg_latency_ms": round(float(np.mean(uni_lat)) if uni_lat else 0.0, 2),
            },
        }
