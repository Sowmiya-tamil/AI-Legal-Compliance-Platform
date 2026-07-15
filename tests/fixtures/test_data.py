"""
tests/fixtures/test_data.py
============================
Reusable test fixtures and sample data for unit and integration tests.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from typing import Dict, List


# ── Sample PII Texts ──────────────────────────────────────────────────────────

SAMPLE_EMAIL_TEXTS: List[str] = [
    "Please send your resume to john.doe@gmail.com for review.",
    "Contact us at support@techcorp.com for assistance.",
    "The registered email is priya.sharma99@yahoo.co.in.",
]

SAMPLE_PHONE_TEXTS: List[str] = [
    "Call us at +91-9876543210 for immediate assistance.",
    "Mobile: 98765 43210 is registered for this account.",
    "Please call +1-800-555-0199 for support.",
]

SAMPLE_AADHAAR_TEXTS: List[str] = [
    "Your Aadhaar number 2345 6789 0123 has been verified.",
    "Please link your Aadhaar 9876-5432-1012 for KYC.",
    "The Aadhaar card number 123456789012 was submitted.",
]

SAMPLE_PAN_TEXTS: List[str] = [
    "The PAN card number ABCPE1234F belongs to the applicant.",
    "Please provide your Permanent Account Number PQRST9876W.",
    "Income tax was filed under PAN AABCP1234C.",
]

SAMPLE_PASSPORT_TEXTS: List[str] = [
    "Passport number A1234567 was issued by Ministry of External Affairs.",
    "The traveler's passport P9876543 is valid until 2028.",
]

SAMPLE_CREDIT_CARD_TEXTS: List[str] = [
    "Card number 4532 1234 5678 9012 was used for the transaction.",
    "The payment was processed using credit card ending in 9012.",
]

SAMPLE_NON_SENSITIVE_TEXTS: List[str] = [
    "The quarterly report shows 15% increase in revenue.",
    "Meeting scheduled for Monday at 10 AM in conference room B.",
    "The IT infrastructure upgrade improves performance by 40%.",
]

SAMPLE_MIXED_PII_TEXT = (
    "Dear John Smith, your Aadhaar number 2345 6789 0123 and PAN ABCPE1234F "
    "have been verified. Please contact us at john@example.com or +91-9876543210. "
    "Your passport A1234567 expires in 2027."
)

NON_PII_TEXT = (
    "The quarterly financial report shows improved performance. "
    "The audit committee reviewed internal controls satisfactorily."
)


# ── Sample Dataset Rows ───────────────────────────────────────────────────────

SAMPLE_DATASET_ROWS: List[Dict] = [
    {"text": SAMPLE_EMAIL_TEXTS[0], "label": "EMAIL"},
    {"text": SAMPLE_PHONE_TEXTS[0], "label": "PHONE"},
    {"text": SAMPLE_AADHAAR_TEXTS[0], "label": "AADHAAR"},
    {"text": SAMPLE_PAN_TEXTS[0], "label": "PAN"},
    {"text": SAMPLE_PASSPORT_TEXTS[0], "label": "PASSPORT"},
    {"text": SAMPLE_CREDIT_CARD_TEXTS[0], "label": "CREDIT_CARD"},
    {"text": "Residing at 42, Park Street, Kolkata 700016.", "label": "ADDRESS"},
    {"text": "Mr. Rajesh Kumar is the account holder.", "label": "PERSON_NAME"},
    {"text": "Employed at Tata Consultancy Services.", "label": "ORGANIZATION"},
    {"text": "Date of birth: 15/08/1990 as per records.", "label": "DOB"},
    {"text": SAMPLE_NON_SENSITIVE_TEXTS[0], "label": "NON_SENSITIVE"},
]

ALL_LABELS: List[str] = [
    "EMAIL", "PHONE", "AADHAAR", "PAN", "PASSPORT",
    "CREDIT_CARD", "ADDRESS", "PERSON_NAME", "ORGANIZATION",
    "DOB", "NON_SENSITIVE",
]


# ── Test Credentials ──────────────────────────────────────────────────────────

TEST_ADMIN_CREDENTIALS: Dict = {
    "username": "test_admin",
    "email": "test_admin@test.com",
    "password": "TestAdmin1",
    "role": "ADMIN",
}

TEST_ANALYST_CREDENTIALS: Dict = {
    "username": "test_analyst",
    "email": "test_analyst@test.com",
    "password": "TestAnalyst1",
    "role": "ANALYST",
}
