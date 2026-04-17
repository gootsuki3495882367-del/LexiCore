import json
import urllib.request
import os

print("Creating PRC dataset...")

data = [
    {
        "id": "prc_cc_001",
        "title": "Civil Code of the People's Republic of China",
        "chapter": "Part I: General Provisions",
        "section": "Article 1",
        "content": "This Law is formulated in accordance with the Constitution for the purposes of protecting the lawful rights and interests of civil subjects, regulating civil relations, maintaining social and economic order, meeting the needs for developing socialism with Chinese characteristics, and carrying forward the core socialist values.",
        "effective_date": "2021-01-01",
        "jurisdiction": "Mainland China",
        "status": "Active",
        "authority_level": "Law"
    },
    {
        "id": "prc_cc_010",
        "title": "Civil Code of the People's Republic of China",
        "chapter": "Part I: General Provisions",
        "section": "Article 10",
        "content": "Civil disputes shall be resolved in accordance with law; where the law is silent, customs may apply, provided that public order and good morals are not violated.",
        "effective_date": "2021-01-01",
        "jurisdiction": "Mainland China",
        "status": "Active",
        "authority_level": "Law"
    },
    {
        "id": "prc_cc_143",
        "title": "Civil Code of the People's Republic of China",
        "chapter": "Part I: General Provisions",
        "section": "Article 143",
        "content": "A civil juristic act is valid if it satisfies the following conditions: (1) the actor has the corresponding capacity for civil conduct; (2) the intention expressed is genuine; and (3) the act does not violate the mandatory provisions of laws and administrative regulations, nor does it offend public order and good morals.",
        "effective_date": "2021-01-01",
        "jurisdiction": "Mainland China",
        "status": "Active",
        "authority_level": "Law"
    },
    {
        "id": "prc_cc_153",
        "title": "Civil Code of the People's Republic of China",
        "chapter": "Part I: General Provisions",
        "section": "Article 153",
        "content": "A civil juristic act that violates the mandatory provisions of laws and administrative regulations is void, unless such mandatory provisions do not render the civil juristic act void. A civil juristic act that offends public order and good morals is void.",
        "effective_date": "2021-01-01",
        "jurisdiction": "Mainland China",
        "status": "Active",
        "authority_level": "Law"
    },
    {
        "id": "prc_cc_465",
        "title": "Civil Code of the People's Republic of China",
        "chapter": "Part III: Contracts",
        "section": "Article 465",
        "content": "A contract legally formed is protected by law. A legally formed contract is legally binding only on the parties thereto, unless otherwise provided by law.",
        "effective_date": "2021-01-01",
        "jurisdiction": "Mainland China",
        "status": "Active",
        "authority_level": "Law"
    },
    {
        "id": "prc_contract_law_008",
        "title": "Contract Law of the People's Republic of China",
        "chapter": "General Provisions",
        "section": "Article 8",
        "content": "A legally established contract shall be legally binding on the parties thereto. The parties shall perform their respective obligations in accordance with the contract, and neither party may arbitrarily modify or rescind the contract.",
        "effective_date": "1999-10-01",
        "jurisdiction": "Mainland China",
        "status": "Expired",
        "authority_level": "Law"
    },
    {
        "id": "prc_contract_law_052",
        "title": "Contract Law of the People's Republic of China",
        "chapter": "Chapter 3: Validity of Contracts",
        "section": "Article 52",
        "content": "A contract is void if it involves any of the following circumstances: (1) a party induces the conclusion of the contract through fraud or duress, thereby harming the interests of the State; (2) malicious collusion is conducted to damage the interests of the State, a collective or a third person; (3) an illegitimate purpose is concealed under the guise of legitimate acts; (4) public interests are damaged; or (5) mandatory provisions of laws and administrative regulations are violated.",
        "effective_date": "1999-10-01",
        "jurisdiction": "Mainland China",
        "status": "Expired",
        "authority_level": "Law"
    },
    {
        "id": "prc_cc_469",
        "title": "Civil Code of the People's Republic of China",
        "chapter": "Part III: Contracts",
        "section": "Article 469",
        "content": "The parties may conclude a contract in written, oral, or other forms. A written form means a form that can tangibly represent the content contained therein, such as a written contract, a letter, a telegram, a telex, or a facsimile.",
        "effective_date": "2021-01-01",
        "jurisdiction": "Mainland China",
        "status": "Active",
        "authority_level": "Law"
    },
    {
        "id": "prc_cc_490",
        "title": "Civil Code of the People's Republic of China",
        "chapter": "Part III: Contracts",
        "section": "Article 490",
        "content": "Where the parties enter into a contract in the form of a contract instrument, the contract is formed at the time when the parties affix their signatures, fingerprints, or seals thereto.",
        "effective_date": "2021-01-01",
        "jurisdiction": "Mainland China",
        "status": "Active",
        "authority_level": "Law"
    },
    {
        "id": "supreme_court_interpretation_contracts_01",
        "title": "Supreme People's Court Interpretation on the Application of the Contract Part of the Civil Code",
        "chapter": "General Provisions",
        "section": "Article 1",
        "content": "Where a People's Court hears a civil dispute case arising from a contract formed after the implementation of the Civil Code, the provisions of the Civil Code shall apply.",
        "effective_date": "2023-12-05",
        "jurisdiction": "Mainland China",
        "status": "Active",
        "authority_level": "Judicial Interpretation"
    }
]

with open(os.path.join(os.path.dirname(__file__), "prc_civil_code.json"), "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=4)
