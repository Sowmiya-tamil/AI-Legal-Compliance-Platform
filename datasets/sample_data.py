"""
datasets/sample_data.py
========================
Synthetic PII dataset generator for the Legal Compliance Platform.

Generates a realistic, balanced dataset of text snippets containing
Personally Identifiable Information (PII) categories relevant to
Indian and international data privacy regulations (GDPR & CCPA).

PII Categories (11 classes):
    EMAIL, PHONE, AADHAAR, PAN, PASSPORT, CREDIT_CARD,
    ADDRESS, PERSON_NAME, ORGANIZATION, DOB, NON_SENSITIVE

Usage:
    python -m datasets.sample_data          # Generates pii_dataset.csv
    from datasets.sample_data import load_or_generate_dataset

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import random
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────

LABEL_EMAIL = "EMAIL"
LABEL_PHONE = "PHONE"
LABEL_AADHAAR = "AADHAAR"
LABEL_PAN = "PAN"
LABEL_PASSPORT = "PASSPORT"
LABEL_CREDIT_CARD = "CREDIT_CARD"
LABEL_ADDRESS = "ADDRESS"
LABEL_PERSON_NAME = "PERSON_NAME"
LABEL_ORGANIZATION = "ORGANIZATION"
LABEL_DOB = "DOB"
LABEL_NON_SENSITIVE = "NON_SENSITIVE"

ALL_LABELS: List[str] = [
    LABEL_EMAIL, LABEL_PHONE, LABEL_AADHAAR, LABEL_PAN, LABEL_PASSPORT,
    LABEL_CREDIT_CARD, LABEL_ADDRESS, LABEL_PERSON_NAME, LABEL_ORGANIZATION,
    LABEL_DOB, LABEL_NON_SENSITIVE,
]

SAMPLES_PER_CLASS: int = 200
RANDOM_SEED: int = 42


# ── Vocabulary ────────────────────────────────────────────────────────────────

_FIRST_NAMES = [
    "Rajesh", "Priya", "Amit", "Sunita", "Vikram", "Anjali", "Suresh", "Kavita",
    "Rahul", "Deepa", "Arjun", "Meena", "Sanjay", "Pooja", "Kiran", "Nisha",
    "Ravi", "Anita", "Manoj", "Rekha", "Arun", "Smita", "Vijay", "Lata",
    "Dinesh", "Usha", "Girish", "Swati", "Sachin", "Geeta", "Nikhil", "Sheela",
    "Pratik", "Vandana", "Rohit", "Neha", "John", "Mary", "Michael", "Sarah",
    "David", "Emily", "James", "Jessica", "Robert", "Ashley", "William", "Amanda",
    "Harpreet", "Gurpreet", "Balvinder", "Jaswinder", "Satnam", "Mandeep",
]

_LAST_NAMES = [
    "Kumar", "Sharma", "Patel", "Singh", "Gupta", "Mehta", "Joshi", "Shah",
    "Verma", "Mishra", "Rao", "Nair", "Pillai", "Reddy", "Iyer", "Murthy",
    "Chatterjee", "Banerjee", "Mukherjee", "Das", "Bose", "Ghosh", "Dey",
    "Sen", "Roy", "Chaudhary", "Pandey", "Tiwari", "Dubey", "Shukla",
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis",
    "Wilson", "Moore", "Taylor", "Anderson", "Thomas", "Jackson", "White",
]

_ORGS = [
    "Tata Consultancy Services Limited", "Infosys Technologies Pvt. Ltd.",
    "Wipro Technologies", "HCL Technologies", "Tech Mahindra",
    "HDFC Bank Limited", "ICICI Bank", "State Bank of India",
    "Reliance Industries Limited", "Hindustan Unilever",
    "Bajaj Finserv", "Axis Bank", "Kotak Mahindra Bank",
    "Larsen & Toubro Limited", "Bharat Petroleum Corporation",
    "Google India Pvt. Ltd.", "Microsoft India", "Amazon India",
    "Flipkart Pvt. Ltd.", "Paytm Payments Bank",
    "KPMG India", "Deloitte India", "Ernst & Young India",
    "PricewaterhouseCoopers", "McKinsey & Company India",
    "Accenture Solutions Pvt. Ltd.", "Capgemini India",
    "Cognizant Technology Solutions", "Mphasis Limited",
    "MedPlus Health Services", "Apollo Hospitals Enterprise",
]

_CITIES = [
    "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Kolkata",
    "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Kochi", "Chandigarh",
    "Bhopal", "Indore", "Nagpur", "Vadodara", "Surat", "Agra",
    "Noida", "Gurgaon", "Mysore", "Coimbatore", "Visakhapatnam",
]

_STATES = [
    "Maharashtra", "Karnataka", "Tamil Nadu", "Delhi", "Telangana",
    "West Bengal", "Gujarat", "Rajasthan", "Uttar Pradesh", "Kerala",
    "Punjab", "Madhya Pradesh", "Andhra Pradesh", "Bihar", "Odisha",
]

_STREETS = [
    "MG Road", "Park Street", "Brigade Road", "Anna Salai", "Linking Road",
    "Connaught Place", "Sector 14", "Banjara Hills", "Jubilee Hills",
    "Koregaon Park", "Indiranagar", "Whitefield", "Bandra", "Andheri",
    "Salt Lake", "Rajarhat", "Adyar", "T Nagar", "Jayanagar",
    "Malviya Nagar", "Vasant Kunj", "Dwarka Sector", "Rohini",
]

_NON_SENSITIVE_SENTENCES = [
    "The quarterly financial report shows a 15% increase in revenue compared to last year.",
    "The meeting is scheduled for next Monday at 10 AM in the main conference room.",
    "Please review the attached document and provide your feedback by end of day.",
    "The project deadline has been extended by two weeks due to technical dependencies.",
    "Our team successfully completed the annual compliance audit ahead of schedule.",
    "The new product launch is planned for the third quarter of the fiscal year.",
    "Please ensure all documentation is submitted before the stipulated deadline.",
    "The board of directors approved the annual budget for the upcoming financial year.",
    "The training session on data security protocols is mandatory for all employees.",
    "The system maintenance window is scheduled for Sunday between 2 AM and 6 AM.",
    "The company has implemented a new policy regarding remote work arrangements.",
    "All employees are required to complete the mandatory cybersecurity training.",
    "The legal department reviewed the contract and found no major compliance issues.",
    "The IT infrastructure upgrade is expected to improve performance by 40 percent.",
    "The customer satisfaction survey results indicate an improvement in service quality.",
    "The annual general meeting will be held at the registered office of the company.",
    "The regulatory authority issued new guidelines on data retention policies.",
    "The risk assessment report has been submitted to the compliance committee.",
    "The software update will fix several critical bugs reported by the QA team.",
    "The financial statements have been prepared in accordance with accounting standards.",
    "Our cloud infrastructure supports automatic scaling based on demand.",
    "The organization follows ISO 27001 information security management standards.",
    "The audit committee reviewed the internal controls and found them satisfactory.",
    "The new data governance framework will be implemented across all business units.",
    "The vendor contract renewal is subject to satisfactory performance review.",
    "Employee performance reviews are conducted on a semi-annual basis.",
    "The data backup procedures are tested monthly to ensure business continuity.",
    "The compliance dashboard provides real-time insights into regulatory adherence.",
    "The marketing team proposed a new digital strategy for the upcoming campaign.",
    "The procurement department reviewed bids from multiple qualified suppliers.",
]


# ── Data Generator Functions ──────────────────────────────────────────────────

def _random_name() -> str:
    return f"{random.choice(_FIRST_NAMES)} {random.choice(_LAST_NAMES)}"


def _random_email(name: Optional[str] = None) -> str:
    domains = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
               "company.com", "techcorp.in", "example.org", "mail.in",
               "yahoo.co.in", "rediffmail.com"]
    if name is None:
        fn = random.choice(_FIRST_NAMES).lower()
        ln = random.choice(_LAST_NAMES).lower()
    else:
        parts = name.lower().split()
        fn, ln = parts[0], parts[-1] if len(parts) > 1 else "user"
    sep = random.choice([".", "_", ""])
    num = random.choice(["", str(random.randint(1, 999))])
    return f"{fn}{sep}{ln}{num}@{random.choice(domains)}"


def _random_phone() -> str:
    formats = [
        lambda: f"+91-{random.randint(7000000000, 9999999999)}",
        lambda: f"+91 {random.randint(70000, 99999)} {random.randint(10000, 99999)}",
        lambda: f"0{random.randint(11, 99)}-{random.randint(1000000, 9999999)}",
        lambda: f"91{random.randint(7000000000, 9999999999)}",
        lambda: f"+1-{random.randint(200, 999)}-{random.randint(100, 999)}-{random.randint(1000, 9999)}",
        lambda: f"({random.randint(200, 999)}) {random.randint(100, 999)}-{random.randint(1000, 9999)}",
        lambda: f"Mobile: {random.randint(70000, 99999)}{random.randint(10000, 99999)}",
    ]
    return random.choice(formats)()


def _random_aadhaar() -> str:
    # 12 digits, first digit not 0 or 1
    d1 = random.randint(2, 9)
    rest = "".join([str(random.randint(0, 9)) for _ in range(11)])
    num = f"{d1}{rest}"
    formats = [
        f"{num[:4]} {num[4:8]} {num[8:]}",
        f"{num[:4]}-{num[4:8]}-{num[8:]}",
        num,
    ]
    return random.choice(formats)


def _random_pan() -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    pan_types = ["P", "C", "H", "F", "A", "T", "B", "L", "J", "G"]
    part1 = "".join(random.choices(letters, k=3))
    part2 = random.choice(pan_types)
    part3 = random.choice(letters)
    digits = "".join([str(random.randint(0, 9)) for _ in range(4)])
    last = random.choice(letters)
    return f"{part1}{part2}{part3}{digits}{last}"


def _random_passport() -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    prefix = random.choice(letters)
    digits = "".join([str(random.randint(0, 9)) for _ in range(7)])
    return f"{prefix}{digits}"


def _random_credit_card() -> str:
    # Luhn-approximate patterns
    prefixes = ["4", "5", "37", "6011"]
    prefix = random.choice(prefixes)
    remaining = 16 - len(prefix)
    num = prefix + "".join([str(random.randint(0, 9)) for _ in range(remaining)])
    formats = [
        f"{num[:4]} {num[4:8]} {num[8:12]} {num[12:]}",
        f"{num[:4]}-{num[4:8]}-{num[8:12]}-{num[12:]}",
        f"ending in {num[-4:]}",
    ]
    return random.choice(formats)


def _random_address() -> str:
    house = random.choice([
        f"{random.randint(1, 999)},",
        f"House No. {random.randint(1, 200)},",
        f"Flat {random.randint(100, 999)},",
        f"Plot {random.randint(1, 100)},",
        f"Door No. {random.randint(1, 200)},",
        f"Wing {random.choice('ABCD')}-{random.randint(100, 999)},",
    ])
    street = random.choice(_STREETS)
    city = random.choice(_CITIES)
    state = random.choice(_STATES)
    pin = f"{random.randint(100000, 999999)}"
    return f"{house} {street}, {city}, {state} {pin}"


def _random_dob() -> str:
    day = random.randint(1, 28)
    month = random.randint(1, 12)
    year = random.randint(1960, 2005)
    month_names = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]
    formats = [
        f"{day:02d}/{month:02d}/{year}",
        f"{day:02d}-{month:02d}-{year}",
        f"{day:02d}.{month:02d}.{year}",
        f"{day} {month_names[month-1]}, {year}",
        f"{month_names[month-1]} {day}, {year}",
        f"{year}-{month:02d}-{day:02d}",
    ]
    return random.choice(formats)


# ── Sentence Templates ────────────────────────────────────────────────────────

def _generate_email_samples(n: int) -> List[Dict]:
    templates = [
        "Please send your documents to {email} for verification and processing.",
        "You can reach the applicant at {email} for further correspondence.",
        "The registered email address is {email} as per our records.",
        "Contact us at {email} for any queries related to your account.",
        "An account confirmation has been sent to {email}.",
        "Notifications will be dispatched to {email} going forward.",
        "The employee's official email address {email} has been registered in the system.",
        "Please send the invoice to {email} before the end of the business day.",
        "All compliance reports must be emailed to {email} every quarter.",
        "The feedback form responses are sent to {email} automatically.",
        "The customer provided {email} as their primary contact email.",
        "Update your profile email to {email} to receive important notifications.",
        "The data subject's email {email} must be anonymized under GDPR Article 17.",
        "Correspondence regarding the claim should be addressed to {email}.",
        "The system will send OTP to {email} for two-factor authentication.",
        "Your session has been linked to the email address {email}.",
        "Account created successfully. Welcome email dispatched to {email}.",
        "The complaint was filed under email ID {email} on the portal.",
        "Subscription confirmation was sent to the email {email}.",
        "The password reset link was emailed to {email} as requested.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        email = _random_email()
        text = template.format(email=email)
        samples.append({"text": text, "label": LABEL_EMAIL, "pii_value": email})
    return samples


def _generate_phone_samples(n: int) -> List[Dict]:
    templates = [
        "Please call us at {phone} for immediate assistance during business hours.",
        "The customer's contact number is {phone} as registered on the portal.",
        "You can reach the applicant on {phone} for telephonic verification.",
        "The helpdesk number {phone} is available Monday to Saturday.",
        "Emergency contact: {phone} for any urgent compliance matters.",
        "The registered mobile number for this account is {phone}.",
        "Please verify your mobile number {phone} by entering the OTP sent to it.",
        "Your delivery will be coordinated via the number {phone}.",
        "The patient's phone number recorded in the system is {phone}.",
        "For technical support, call {phone} between 9 AM and 6 PM IST.",
        "The employee has provided {phone} as the alternate contact number.",
        "Send the verification SMS to {phone} as provided during registration.",
        "The GDPR data subject request was submitted via phone {phone}.",
        "Our customer care is reachable at {phone} round the clock.",
        "The account is linked to mobile number {phone} for OTP delivery.",
        "The transaction alert will be sent to phone number {phone}.",
        "WhatsApp support is available at {phone} for premium customers.",
        "Please update your phone number from the current {phone} if it has changed.",
        "The compliance officer's direct line is {phone}.",
        "Contact the branch at {phone} to schedule an appointment.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        phone = _random_phone()
        text = template.format(phone=phone)
        samples.append({"text": text, "label": LABEL_PHONE, "pii_value": phone})
    return samples


def _generate_aadhaar_samples(n: int) -> List[Dict]:
    templates = [
        "Your Aadhaar number {aadhaar} has been successfully verified by the UIDAI system.",
        "Please link your Aadhaar {aadhaar} to avail direct benefit transfers.",
        "The Aadhaar card number {aadhaar} was submitted along with the application.",
        "Aadhaar {aadhaar} is required for KYC verification as per RBI guidelines.",
        "The biometric data linked to Aadhaar {aadhaar} could not be authenticated.",
        "e-Aadhaar download is available for Aadhaar number {aadhaar}.",
        "Your Aadhaar {aadhaar} has been masked for security in the records.",
        "Subsidy will be credited to the bank account linked to Aadhaar {aadhaar}.",
        "The Aadhaar seeding request for {aadhaar} has been processed.",
        "Aadhaar based authentication failed for the number {aadhaar}.",
        "The individual's Aadhaar number {aadhaar} is stored in the encrypted database.",
        "Please provide your Aadhaar {aadhaar} for identity verification purposes.",
        "The data breach exposed Aadhaar numbers including {aadhaar} of citizens.",
        "As per GDPR Article 9, biometric data in Aadhaar {aadhaar} requires explicit consent.",
        "Aadhaar {aadhaar} is now linked to your PAN for income tax purposes.",
        "The enrollment ID associated with Aadhaar {aadhaar} is being processed.",
        "Virtual ID generated for Aadhaar {aadhaar} for tokenized authentication.",
        "The Aadhaar number {aadhaar} was used to verify residency for the application.",
        "UIDAI records show Aadhaar {aadhaar} was last authenticated on the portal.",
        "Your Aadhaar {aadhaar} must be updated if your address has changed.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        aadhaar = _random_aadhaar()
        text = template.format(aadhaar=aadhaar)
        samples.append({"text": text, "label": LABEL_AADHAAR, "pii_value": aadhaar})
    return samples


def _generate_pan_samples(n: int) -> List[Dict]:
    templates = [
        "The PAN card number {pan} belongs to the individual as per Income Tax records.",
        "Please provide your Permanent Account Number {pan} for tax filing purposes.",
        "The income tax return was filed under PAN {pan} for the assessment year.",
        "PAN {pan} is mandatory for transactions exceeding Rs. 50,000 in cash.",
        "The TDS certificate has been issued against PAN {pan}.",
        "Aadhaar-PAN linking is pending for the PAN number {pan}.",
        "The employee's PAN {pan} has been submitted to the HR department.",
        "Form 26AS is available for the taxpayer with PAN {pan} on the IT portal.",
        "The investment declaration was submitted against PAN {pan}.",
        "The bank account is linked to PAN {pan} for interest income reporting.",
        "The transaction was reported under PAN {pan} in the annual information return.",
        "Your PAN {pan} is required to open a Demat account with the broker.",
        "The GST registration is linked to the proprietor's PAN {pan}.",
        "Income from salary was credited to the account holder with PAN {pan}.",
        "TRACES data shows TDS credits available for PAN {pan}.",
        "The refund of Rs. 12,500 was processed for PAN {pan}.",
        "The company director's PAN {pan} is registered with MCA.",
        "Section 139AA requires mandatory Aadhaar-PAN linking for PAN {pan}.",
        "High-value transactions were flagged against PAN {pan} by the IT department.",
        "The PAN {pan} must be quoted on all financial documents above threshold.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        pan = _random_pan()
        text = template.format(pan=pan)
        samples.append({"text": text, "label": LABEL_PAN, "pii_value": pan})
    return samples


def _generate_passport_samples(n: int) -> List[Dict]:
    templates = [
        "Passport number {passport} was issued by the Ministry of External Affairs.",
        "The traveler's passport {passport} is valid until December 2028.",
        "Please submit a copy of your passport {passport} for visa processing.",
        "The passport {passport} was scanned at the port of entry.",
        "International travel requires a valid passport. Passport {passport} expires next year.",
        "The data page of passport {passport} contains biometric information.",
        "The visa application requires your passport number {passport} for processing.",
        "Border security scanned passport {passport} at the immigration checkpoint.",
        "The flight booking is registered under passport number {passport}.",
        "The scholarship application requires a notarized copy of passport {passport}.",
        "Passport {passport} was reported lost and a FIR has been filed.",
        "The employment visa was stamped on passport {passport}.",
        "The E-Passport {passport} contains a microchip with biometric data.",
        "Please verify that passport {passport} has at least 6 months of validity.",
        "The travel insurance policy is linked to passport {passport}.",
        "Customs declaration was filed under passport number {passport}.",
        "The personal data on passport {passport} is protected under the Privacy Act.",
        "The hotel registration form requires your passport number {passport}.",
        "Passport {passport} has been renewed; the old number is now invalid.",
        "The data controller stores passport {passport} for compliance with immigration law.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        passport = _random_passport()
        text = template.format(passport=passport)
        samples.append({"text": text, "label": LABEL_PASSPORT, "pii_value": passport})
    return samples


def _generate_credit_card_samples(n: int) -> List[Dict]:
    templates = [
        "The credit card number {card} was used for the unauthorized transaction.",
        "Your card {card} has been charged Rs. 4,500 for the subscription renewal.",
        "Card {card} has been blocked due to suspicious activity detected.",
        "The payment was processed using credit card {card} on our secure gateway.",
        "Card number {card} must be masked in compliance with PCI DSS standards.",
        "The data breach exposed credit card numbers including {card}.",
        "Refund of Rs. 2,000 has been initiated to card {card}.",
        "The EMI is scheduled against credit card {card} for 12 months.",
        "Card {card} is registered for auto-debit of insurance premium.",
        "The transaction limit has been increased for card {card}.",
        "A dispute was raised for the charge on card {card} dated last Friday.",
        "Your credit card {card} statement for the month of June is ready.",
        "Card number {card} is linked to your rewards account.",
        "The card {card} was compromised and must be replaced immediately.",
        "Online fraud was reported for card {card} used at a foreign merchant.",
        "The credit limit on card {card} has been revised upward.",
        "Card {card} was used for a purchase at an international merchant.",
        "The bank will send an OTP for verification before processing card {card}.",
        "Under PCI DSS, card {card} data must be encrypted at rest and in transit.",
        "The cardholder's card {card} is eligible for cashback on grocery purchases.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        card = _random_credit_card()
        text = template.format(card=card)
        samples.append({"text": text, "label": LABEL_CREDIT_CARD, "pii_value": card})
    return samples


def _generate_address_samples(n: int) -> List[Dict]:
    templates = [
        "The registered correspondence address is {address}.",
        "Deliveries are to be made to {address} between 9 AM and 5 PM.",
        "The applicant's residential address as per records is {address}.",
        "The company's registered office is located at {address}.",
        "Police verification was conducted at the address {address}.",
        "The voter ID lists the address as {address} for the cardholder.",
        "Utility bills show the address {address} for the account holder.",
        "The property documents confirm ownership at {address}.",
        "The lease agreement covers the premises at {address}.",
        "Under GDPR, the data subject's address {address} must be protected.",
        "The courier was dispatched to {address} with tracking number KL12345.",
        "The field audit was conducted at the office located at {address}.",
        "Address verification letter was sent to {address} for confirmation.",
        "The individual's permanent address on record is {address}.",
        "The tax demand notice was served at {address} via speed post.",
        "Banking correspondence is directed to {address} as per customer records.",
        "The GPS coordinates match the declared address {address}.",
        "The summons was delivered to the address {address} on record.",
        "Insurance policy lists the risk address as {address}.",
        "Please update your address from the current {address} in our database.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        address = _random_address()
        text = template.format(address=address)
        samples.append({"text": text, "label": LABEL_ADDRESS, "pii_value": address})
    return samples


def _generate_person_name_samples(n: int) -> List[Dict]:
    templates = [
        "Mr. {name} has submitted the application for data access review.",
        "The account holder is {name} as per the KYC records on file.",
        "Ms. {name} is the primary data subject in this compliance case.",
        "The medical records belong to patient {name} admitted on Monday.",
        "Employee {name} has requested access to their personal data.",
        "The data protection officer listed {name} as the controller's representative.",
        "The legal guardian of the minor is {name} as per court records.",
        "The beneficiary nominated in the policy is {name}.",
        "{name} has filed a complaint under GDPR Article 77 with the supervisory authority.",
        "The director {name} signed the board resolution on behalf of the company.",
        "The contract is executed between the company and {name} as an individual.",
        "The deposition was recorded in the name of {name} by the notary.",
        "The certificate of completion was issued to {name} by the institution.",
        "The police report names {name} as the complainant in the matter.",
        "{name} is listed as the sole proprietor of the registered business.",
        "The HR records identify {name} as the employee joining on the first.",
        "Under the Privacy Act, {name}'s personal data cannot be disclosed.",
        "The insurance claim was filed by {name} for the insured vehicle.",
        "The data breach notification was sent to {name} as a data subject.",
        "The court order was issued in favor of the applicant {name}.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        name = _random_name()
        text = template.format(name=name)
        samples.append({"text": text, "label": LABEL_PERSON_NAME, "pii_value": name})
    return samples


def _generate_organization_samples(n: int) -> List[Dict]:
    templates = [
        "The data controller is {org}, registered under the Companies Act.",
        "The employee works with {org} as a senior software engineer.",
        "{org} has appointed a Data Protection Officer as required by GDPR.",
        "The personal data is processed by {org} under a legitimate interest basis.",
        "The contract was executed between the individual and {org} in Mumbai.",
        "{org} has implemented a data retention policy in line with CCPA requirements.",
        "The whistleblower filed a complaint against {org} for data misuse.",
        "The audit was commissioned by {org} to assess GDPR compliance status.",
        "{org} is a data processor acting on behalf of the data controller.",
        "The privacy policy of {org} has been updated to reflect new regulations.",
        "The service agreement with {org} includes a data processing addendum.",
        "SEBI has directed {org} to submit its data governance report.",
        "{org} collects biometric data for access control at its premises.",
        "The third-party vendor {org} handles customer support data processing.",
        "{org} disclosed the personal data of employees without obtaining consent.",
        "The subsidiary of {org} is subject to GDPR as it processes EU citizen data.",
        "The data protection impact assessment was filed by {org} with the authority.",
        "{org} has signed the standard contractual clauses for international transfers.",
        "The RBI imposed a penalty on {org} for non-compliance with data guidelines.",
        "The joint venture between the company and {org} involves shared data access.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        org = random.choice(_ORGS)
        text = template.format(org=org)
        samples.append({"text": text, "label": LABEL_ORGANIZATION, "pii_value": org})
    return samples


def _generate_dob_samples(n: int) -> List[Dict]:
    templates = [
        "The individual's date of birth is {dob} as per the birth certificate.",
        "DOB: {dob} — confirmed by the Aadhaar card on file.",
        "The applicant was born on {dob} and meets the age eligibility criteria.",
        "As per records, the date of birth is {dob} for the account holder.",
        "The passport was issued to a person born on {dob}.",
        "The age of the data subject, born on {dob}, is 34 years.",
        "Insurance premium is calculated based on date of birth {dob}.",
        "The pension scheme was initiated for the employee born on {dob}.",
        "Under COPPA, individuals born on {dob} may be classified as minors.",
        "The voter registration lists the date of birth as {dob}.",
        "The medical record indicates the patient's date of birth as {dob}.",
        "The employment contract specifies the employee's date of birth as {dob}.",
        "The loan application lists the applicant's DOB as {dob}.",
        "Biometric enrollment records show date of birth {dob} for this individual.",
        "The school admission form records DOB as {dob} for the student.",
        "The driving license was issued to an individual born on {dob}.",
        "Under GDPR, date of birth {dob} is classified as personal data.",
        "The scholarship eligibility was verified against date of birth {dob}.",
        "The individual born on {dob} falls under the senior citizen tax exemption.",
        "The claim form lists the insured's date of birth as {dob}.",
    ]
    samples = []
    for _ in range(n):
        template = random.choice(templates)
        dob = _random_dob()
        text = template.format(dob=dob)
        samples.append({"text": text, "label": LABEL_DOB, "pii_value": dob})
    return samples


def _generate_non_sensitive_samples(n: int) -> List[Dict]:
    samples = []
    base = _NON_SENSITIVE_SENTENCES.copy()
    while len(base) < n:
        base.extend(_NON_SENSITIVE_SENTENCES)
    selected = random.sample(base, n)
    for text in selected:
        samples.append({"text": text, "label": LABEL_NON_SENSITIVE, "pii_value": ""})
    return samples


# ── Dataset Assembly ──────────────────────────────────────────────────────────

def generate_dataset(samples_per_class: int = SAMPLES_PER_CLASS) -> pd.DataFrame:
    """
    Generate the complete PII dataset with balanced class distribution.

    Args:
        samples_per_class: Number of samples to generate per PII category.

    Returns:
        pd.DataFrame: DataFrame with columns: text, label, pii_value.
    """
    random.seed(RANDOM_SEED)
    logger.info("Generating PII dataset with %d samples per class...", samples_per_class)

    all_samples: List[Dict] = []

    generators = {
        LABEL_EMAIL: _generate_email_samples,
        LABEL_PHONE: _generate_phone_samples,
        LABEL_AADHAAR: _generate_aadhaar_samples,
        LABEL_PAN: _generate_pan_samples,
        LABEL_PASSPORT: _generate_passport_samples,
        LABEL_CREDIT_CARD: _generate_credit_card_samples,
        LABEL_ADDRESS: _generate_address_samples,
        LABEL_PERSON_NAME: _generate_person_name_samples,
        LABEL_ORGANIZATION: _generate_organization_samples,
        LABEL_DOB: _generate_dob_samples,
        LABEL_NON_SENSITIVE: _generate_non_sensitive_samples,
    }

    for label, generator in generators.items():
        class_samples = generator(samples_per_class)
        all_samples.extend(class_samples)
        logger.debug("Generated %d samples for class: %s", len(class_samples), label)

    df = pd.DataFrame(all_samples)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    logger.info(
        "Dataset generated: %d total samples, %d classes.",
        len(df), df["label"].nunique()
    )
    return df


def save_dataset(df: pd.DataFrame, filepath: str) -> None:
    """
    Save the dataset to a CSV file.

    Args:
        df:       The dataset DataFrame.
        filepath: Destination CSV file path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False, encoding="utf-8")
    logger.info("Dataset saved: %s (%d rows)", filepath, len(df))


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load a PII dataset from a CSV file.

    Args:
        filepath: Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found: {filepath}")
    df = pd.read_csv(filepath, encoding="utf-8")
    logger.info("Dataset loaded: %s (%d rows)", filepath, len(df))
    return df


def load_or_generate_dataset(filepath: str, force_regenerate: bool = False) -> pd.DataFrame:
    """
    Load the dataset from disk if it exists, otherwise generate and save it.

    Args:
        filepath:         Path to the CSV dataset file.
        force_regenerate: If True, regenerate even if the file exists.

    Returns:
        pd.DataFrame: The PII dataset.
    """
    if not force_regenerate and os.path.exists(filepath):
        logger.info("Loading existing dataset from: %s", filepath)
        return load_dataset(filepath)

    logger.info("Generating new dataset...")
    df = generate_dataset()
    save_dataset(df, filepath)
    return df


def get_dataset_statistics(df: pd.DataFrame) -> Dict:
    """
    Compute summary statistics for the dataset.

    Args:
        df: The PII dataset DataFrame.

    Returns:
        Dict: Statistics including class distribution, text lengths, etc.
    """
    stats = {
        "total_samples": len(df),
        "num_classes": df["label"].nunique(),
        "class_distribution": df["label"].value_counts().to_dict(),
        "class_percentages": (df["label"].value_counts(normalize=True) * 100).round(2).to_dict(),
        "text_length_stats": {
            "min": int(df["text"].str.len().min()),
            "max": int(df["text"].str.len().max()),
            "mean": round(float(df["text"].str.len().mean()), 2),
            "median": round(float(df["text"].str.len().median()), 2),
        },
        "word_count_stats": {
            "min": int(df["text"].str.split().str.len().min()),
            "max": int(df["text"].str.split().str.len().max()),
            "mean": round(float(df["text"].str.split().str.len().mean()), 2),
        },
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated(subset=["text"]).sum()),
    }
    return stats


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    try:
        from backend.config.settings import settings
        dataset_path = settings.DATASET_PATH
    except Exception:
        dataset_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "pii_dataset.csv"
        )

    df = load_or_generate_dataset(dataset_path, force_regenerate=True)
    stats = get_dataset_statistics(df)

    print("\n" + "=" * 60)
    print("  PII Dataset Generation Complete")
    print("=" * 60)
    print(f"  Total samples : {stats['total_samples']:,}")
    print(f"  Classes       : {stats['num_classes']}")
    print(f"  Saved to      : {dataset_path}")
    print("\nClass Distribution:")
    for label, count in sorted(stats["class_distribution"].items()):
        pct = stats["class_percentages"][label]
        print(f"  {label:<20} : {count:>4} samples ({pct:.1f}%)")
    print("=" * 60)
