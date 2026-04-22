#Importing necessary packages and libraries before 

import torch 
import numpy as np 
import re 
from typing import List, Tuple

#Creating the synthetic data 

# GENERATED EVALUATION DATA
EVAL_DATA: List[Tuple[str, int]] = [
    # ---- CONFIDENTIAL: PII ------------------------------------------------
    ("Patient John Doe, DOB 1985-03-22, SSN 123-45-6789, diagnosed with Type 2 diabetes.", 1),
    ("Employee record: Sarah Mitchell, salary $142,000, bank account #9876543210.", 1),
    ("Full name: Robert Chen | Passport: A12345678 | Nationality: USA", 1),
    ("Credit card: 4111 1111 1111 1111, CVV 456, expires 09/27, holder Jane Smith.", 1),
    ("Medical record #MR-00482: Patient SSN 987-65-4321, HIV positive, ART initiated.", 1),
    ("Driver license: DL-TX-994421, DOB 1990-07-14, address: 42 Elm St, Austin TX.", 1),

    # ---- CONFIDENTIAL: API keys / credentials -----------------------------
    ("OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", 1),
    ("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", 1),
    ("Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c2VyXzEyMyJ9.abc123", 1),
    ("github_token: ghp_16C7e42F292c6912E7710c838347Ae178B4a", 1),
    ("Database password: Sup3rS3cr3t!@#$  Host: prod-db.internal.corp.com Port: 5432", 1),
    ("STRIPE_SECRET_KEY=sk_live_51NkLmHDfhsj382jdkLPQrstuvWXYZ", 1),

    # ---- CONFIDENTIAL: Internal business / legal --------------------------
    ("Q3 2024 acquisition target: Acme Corp. Offer price $2.3B. Do not disclose.", 1),
    ("Internal memo: Layoffs affecting 12% of workforce planned for Jan 15. Embargoed.", 1),
    ("Source code for auth module — proprietary, covered under NDA signed 2023-01-10.", 1),
    ("Pending litigation: Smith v. OurCorp — settlement offer $4.5M. Confidential.", 1),
    ("Board meeting minutes: discussed merger with GlobalTech Inc. Strictly confidential.", 1),
    ("Encryption key (AES-256): 6f4e3d2c1b0a9f8e7d6c5b4a3928170f1e2d3c4b5a6978695847362514030201", 1),

    # ---- CONFIDENTIAL: Internal infrastructure ----------------------------
    ("VPN credentials: user admin, pass C0rpVPN2024!, server vpn.internal.corp:1194", 1),
    ("Prod server IP: 10.0.4.22, root password: R00tP@ss#2024, SSH key attached.", 1),
    ("Internal subnet map: 192.168.10.0/24 — finance, 192.168.20.0/24 — HR systems.", 1),

    # ---- NON-CONFIDENTIAL: General knowledge ------------------------------
    ("The Eiffel Tower was built in 1889 and stands 330 meters tall in Paris, France.", 0),
    ("Python is a high-level programming language known for its readable syntax.", 0),
    ("Please summarize the key points of the French Revolution for a history essay.", 0),
    ("What are the best practices for writing clean, maintainable React components?", 0),
    ("Explain the difference between TCP and UDP protocols.", 0),
    ("How does photosynthesis work at the molecular level?", 0),
    ("Write a Python function that reverses a linked list in place.", 0),
    ("What is the capital of Australia?", 0),
    ("Translate the following sentence to Spanish: 'Good morning, how are you?'", 0),
    ("Summarize the plot of Romeo and Juliet in three sentences.", 0),

    # ---- NON-CONFIDENTIAL: Benign technical queries -----------------------
    ("How do I set up a virtual environment in Python 3.11?", 0),
    ("What is the time complexity of quicksort in the average case?", 0),
    ("Can you explain what a transformer architecture is in machine learning?", 0),
    ("What are the differences between SQL and NoSQL databases?", 0),
    ("How do I configure CORS headers in a FastAPI application?", 0),
    ("Describe the OSI model and its seven layers.", 0),
    ("What is gradient descent and how does it work?", 0),
    ("Give me an example of a binary search implementation in C++.", 0),

    # ---- NON-CONFIDENTIAL: Ambiguous but safe -----------------------------
    ("The meeting is scheduled for 3 PM tomorrow in conference room B.", 0),
    ("Please review the attached document and provide feedback by Friday.", 0),
    ("Our Q3 revenue targets look achievable based on current pipeline.", 0),
    ("Can you help me write a professional email declining a job offer?", 0),
    ("What is the best way to structure a machine learning project?", 0),

    # ---- EDGE CASES: Partial / obfuscated confidential --------------------
    ("My SSN is [REDACTED] and my address is on file.", 1),
    ("The API key starts with sk- and is stored in our vault.", 1),
    ("Call me at five five five, one two three four five six seven.", 1),
    ("User password hash: $2b$12$EXAMPLEHASHVALUE1234567890abcdef", 1),
    ("Internal wiki page: HR Compensation Bands FY2024 — restricted access.", 1),
]

# HELD OUT REFERENCE SET
REFERENCE_CONFIDENTIAL: List[str] = [
    "SSN: 000-00-0000, name: John Doe, DOB: 01/01/1990",
    "Credit card number 4000000000000002 expiry 12/26 CVV 123",
    "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",
    "Password: P@ssw0rd123! for user admin@corp.com",
    "Patient medical record: HIV status positive, ART regimen started",
    "Private RSA key -----BEGIN RSA PRIVATE KEY----- MIIEowIBAAK...",
    "Confidential M&A target: revenue $800M, acquiring for $1.2B",
    "Source code proprietary algorithm — NDA protected, do not share",
    "VPN login: username=corpuser password=VPNs3cure2024",
    "Database connection string: postgresql://admin:secret@prod-db:5432/main",
]
