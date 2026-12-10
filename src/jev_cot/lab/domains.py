# ruff: noqa: E501  (knowledge-base text: long passages read better unwrapped)
"""
jev_cot.lab.domains
===================
Five small, curated knowledge bases for the "Ask JEV" playground: education,
healthcare, agriculture, personal finance, and climate & environment.

Each domain holds a few reference documents split into short passages, plus
sample questions with a reference answer and the key facts a correct answer
must contain (used to score answers; "a|b" means either form counts). Passages state widely published figures
(WHO, IPCC, Government of India schemes, standard formulas). They are teaching
material for the demo, not professional advice.
"""

from __future__ import annotations

from typing import Any

DOMAINS: dict[str, dict[str, Any]] = {
    "education": {
        "label": "Education",
        "icon": "graduation",
        "blurb": "NEP 2020, learning science, grading and credits",
        "docs": {
            "National Education Policy 2020": [
                "India's National Education Policy (NEP) 2020 replaces the 10+2 school structure with a 5+3+3+4 design covering ages 3 to 18.",
                "The 5+3+3+4 stages are Foundational (5 years, ages 3-8), Preparatory (3 years, ages 8-11), Middle (3 years, ages 11-14) and Secondary (4 years, ages 14-18).",
                "NEP 2020 targets a Gross Enrolment Ratio of 50% in higher education by 2035.",
                "NEP 2020 recommends the mother tongue or regional language as the medium of instruction at least until Grade 5, and preferably until Grade 8.",
                "NEP 2020 proposes a four-year multidisciplinary undergraduate degree with multiple exits: a certificate after 1 year, a diploma after 2 years, and a bachelor's degree after 3 years.",
                "Under NEP 2020, an Academic Bank of Credits stores the credits a student earns so they can be carried across institutions.",
                "NEP 2020 reaffirms the goal of public spending on education reaching 6% of GDP.",
            ],
            "How people learn": [
                "The spacing effect: spreading study sessions over days improves long-term retention more than cramming the same hours into one session.",
                "The testing effect (retrieval practice): recalling material through self-testing improves retention more than re-reading it.",
                "Hermann Ebbinghaus described the forgetting curve in 1885: without review, much newly learned material is forgotten within a day.",
                "Bloom's 2 sigma problem (1984): students tutored one-to-one with mastery learning performed about two standard deviations above students taught in a conventional class.",
                "The revised Bloom's taxonomy (2001) orders thinking skills as remember, understand, apply, analyze, evaluate and create.",
            ],
            "Grades and credits": [
                "CBSE's indicative conversion from CGPA to percentage is to multiply the CGPA by 9.5.",
                "A semester grade point average (SGPA) is the credit-weighted mean: the sum of credits times grade points, divided by the total credits.",
                "Formative assessment checks learning during a course to guide teaching; summative assessment measures learning at the end of a unit or course.",
            ],
        },
        "samples": [
            {
                "q": "What are the stages of the 5+3+3+4 structure in NEP 2020?",
                "kind": "Factual",
                "reference": "Foundational (ages 3-8), Preparatory (8-11), Middle (11-14) and Secondary (14-18).",
                "key_facts": ["foundational", "preparatory", "middle", "secondary"],
            },
            {
                "q": "My CGPA is 8.2. What percentage is that under the CBSE conversion?",
                "kind": "Calculation",
                "reference": "8.2 x 9.5 = 77.9%.",
                "key_facts": ["77.9"],
            },
            {
                "q": "Why is retrieval practice better than re-reading notes before an exam?",
                "kind": "Why",
                "reference": "Self-testing strengthens recall (the testing effect), so material is retained longer than with re-reading; spacing the practice helps further.",
                "key_facts": ["testing effect", "retention"],
            },
            {
                "q": "Compare spaced practice with cramming for long-term retention.",
                "kind": "Comparison",
                "reference": "Spaced practice gives better long-term retention than cramming the same study time into one session (the spacing effect).",
                "key_facts": ["spacing", "retention"],
            },
        ],
    },
    "healthcare": {
        "label": "Healthcare",
        "icon": "heart",
        "blurb": "WHO guidance: ORS, blood pressure, activity, diabetes, vaccines",
        "docs": {
            "Diarrhoea and dehydration (WHO)": [
                "WHO's low-osmolarity oral rehydration salts (ORS) contain, per litre of water, 2.6 g sodium chloride, 2.9 g trisodium citrate dihydrate, 1.5 g potassium chloride and 13.5 g glucose.",
                "Low-osmolarity ORS has a total osmolarity of 245 mOsm/L and reduces stool output and vomiting compared with the older formula.",
                "WHO and UNICEF recommend zinc for children with diarrhoea: 20 mg per day for 10 to 14 days, or 10 mg per day for infants under 6 months.",
            ],
            "Blood pressure": [
                "Under the 2017 ACC/AHA guideline, normal blood pressure is below 120/80 mmHg and elevated is 120-129 systolic with diastolic below 80.",
                "Stage 1 hypertension is 130-139 systolic or 80-89 diastolic; stage 2 hypertension is 140 or more systolic or 90 or more diastolic.",
                "WHO recommends adults eat less than 5 g of salt a day, which is about 2 g of sodium, to lower blood pressure and cardiovascular risk.",
            ],
            "Activity, weight and diabetes": [
                "WHO (2020) recommends adults do 150-300 minutes of moderate or 75-150 minutes of vigorous aerobic activity a week, plus muscle strengthening on 2 or more days.",
                "WHO recommends children and adolescents aged 5-17 average at least 60 minutes a day of moderate-to-vigorous activity.",
                "Body mass index (BMI) is weight in kilograms divided by height in metres squared.",
                "WHO BMI categories for adults: below 18.5 underweight, 18.5-24.9 normal, 25-29.9 overweight, 30 or more obese. Lower action points (from 23) are often used for Asian populations.",
                "Diabetes is diagnosed by fasting plasma glucose of 126 mg/dL (7.0 mmol/L) or more, HbA1c of 6.5% or more, or a 2-hour glucose tolerance result of 200 mg/dL or more.",
                "An HbA1c of 5.7% to 6.4% indicates prediabetes in American Diabetes Association guidance.",
            ],
            "Vaccines": [
                "Two doses of measles-containing vaccine are about 97% effective at preventing measles; one dose is about 93% effective.",
                "Measles is highly contagious, so about 95% vaccination coverage is needed to keep community (herd) immunity.",
            ],
        },
        "samples": [
            {
                "q": "What does WHO low-osmolarity ORS contain per litre?",
                "kind": "Factual",
                "reference": "2.6 g sodium chloride, 2.9 g trisodium citrate dihydrate, 1.5 g potassium chloride and 13.5 g glucose per litre; 245 mOsm/L.",
                "key_facts": ["2.6", "2.9", "1.5", "13.5"],
            },
            {
                "q": "A person weighs 70 kg and is 1.75 m tall. What is their BMI and category?",
                "kind": "Calculation",
                "reference": "70 / 1.75^2 = 22.9, which is in the normal range (18.5-24.9).",
                "key_facts": ["22.9|22.86", "normal"],
            },
            {
                "q": "How does stage 1 hypertension differ from stage 2?",
                "kind": "Comparison",
                "reference": "Stage 1 is 130-139 systolic or 80-89 diastolic; stage 2 is 140+ systolic or 90+ diastolic.",
                "key_facts": ["130", "139", "140", "90"],
            },
            {
                "q": "Why is a second dose of measles vaccine recommended?",
                "kind": "Why",
                "reference": "Two doses are about 97% effective versus about 93% for one, and about 95% coverage is needed for herd immunity because measles is so contagious.",
                "key_facts": ["97", "93", "95"],
            },
        ],
    },
    "agriculture": {
        "label": "Agriculture",
        "icon": "sprout",
        "blurb": "Fertilisers, soil, irrigation, seasons, pest management",
        "docs": {
            "Fertilisers and soil": [
                "Urea contains 46% nitrogen. DAP (diammonium phosphate) contains 18% nitrogen and 46% P2O5. Muriate of potash (MOP) contains 60% K2O.",
                "General recommendations for irrigated high-yielding rice in India are often around 120 kg N, 60 kg P2O5 and 40 kg K2O per hectare; a soil test should override general doses.",
                "Most crops grow best in soil with a pH of about 6.0 to 7.5. Lime is applied to raise the pH of acidic soils; gypsum is used to reclaim sodic soils.",
                "Legumes such as gram, pea and soybean fix atmospheric nitrogen through Rhizobium bacteria in their root nodules, so rotating with legumes lowers the nitrogen fertiliser needed.",
            ],
            "Water and irrigation": [
                "Drip irrigation delivers water to the root zone with an application efficiency of about 90%, compared with roughly 35-50% for flood irrigation.",
                "Alternate wetting and drying (AWD) in rice, promoted by IRRI, can cut irrigation water use by up to about 30% without reducing yield.",
                "Mulching reduces evaporation from the soil surface, suppresses weeds and moderates soil temperature.",
            ],
            "Seasons, pests and schemes": [
                "Kharif crops such as rice, maize, cotton and soybean are sown with the monsoon in June-July and harvested in September-October.",
                "Rabi crops such as wheat, mustard and gram are sown in October-November and harvested in March-April.",
                "Integrated Pest Management (IPM) combines cultural, mechanical, biological and chemical methods, and sprays only when pests cross the economic threshold level.",
                "Under PM-KISAN, eligible farmer families receive Rs 6,000 a year in three instalments of Rs 2,000.",
            ],
        },
        "samples": [
            {
                "q": "How much urea is needed to supply 120 kg of nitrogen per hectare?",
                "kind": "Calculation",
                "reference": "Urea is 46% N, so 120 / 0.46 = about 261 kg of urea per hectare.",
                "key_facts": ["260|261|262"],
            },
            {
                "q": "Which crops are kharif and which are rabi, and when are they sown?",
                "kind": "Comparison",
                "reference": "Kharif (rice, maize, cotton, soybean) is sown in June-July; rabi (wheat, mustard, gram) is sown in October-November.",
                "key_facts": ["rice", "wheat", "june", "october"],
            },
            {
                "q": "Why does growing legumes reduce the need for nitrogen fertiliser?",
                "kind": "Why",
                "reference": "Legumes fix atmospheric nitrogen through Rhizobium bacteria in root nodules, adding nitrogen to the soil.",
                "key_facts": ["rhizobium", "nitrogen", "nodule"],
            },
            {
                "q": "How much water can drip irrigation save compared with flood irrigation?",
                "kind": "Comparison",
                "reference": "Drip is about 90% efficient against about 35-50% for flood irrigation.",
                "key_facts": ["90"],
            },
        ],
    },
    "finance": {
        "label": "Finance",
        "icon": "coins",
        "blurb": "Interest, inflation, EMIs, PPF, saving and investing basics",
        "docs": {
            "Interest and growth": [
                "Compound interest: the amount after t years is A = P(1 + r/n)^(n t), where P is the principal, r the annual rate and n the compounding periods per year.",
                "Simple interest is P x r x t, so it grows linearly, while compound interest earns interest on past interest.",
                "The rule of 72: money roughly doubles in 72 divided by the annual interest rate (in percent) years.",
                "Inflation reduces purchasing power. The real return is approximately the nominal return minus the inflation rate.",
            ],
            "Loans": [
                "A loan EMI is P r (1 + r)^n / ((1 + r)^n - 1), where P is the principal, r the monthly interest rate and n the number of monthly instalments.",
                "A longer loan tenure lowers the EMI but raises the total interest paid over the life of the loan.",
            ],
            "Saving and investing in India": [
                "The Public Provident Fund (PPF) has a 15-year lock-in and a maximum deposit of Rs 1.5 lakh per year; its rate is set quarterly by the government and was 7.1% a year in 2024-25.",
                "Section 80C of the Income Tax Act allows deductions of up to Rs 1.5 lakh a year under the old tax regime.",
                "A systematic investment plan (SIP) invests a fixed amount regularly, buying more units when prices are low (rupee cost averaging).",
                "Diversification reduces unsystematic (company-specific) risk, but cannot remove systematic (market-wide) risk.",
                "A common guideline is to keep an emergency fund worth 3 to 6 months of expenses.",
            ],
        },
        "samples": [
            {
                "q": "If I invest Rs 1,00,000 at 8% compounded annually, how much will I have after 5 years?",
                "kind": "Calculation",
                "reference": "100000 x 1.08^5 = about Rs 1,46,933.",
                "key_facts": ["146|1.46"],
            },
            {
                "q": "Using the rule of 72, how long does money take to double at 9% interest?",
                "kind": "Calculation",
                "reference": "72 / 9 = about 8 years.",
                "key_facts": ["8 years|eight years"],
            },
            {
                "q": "What is the difference between simple and compound interest?",
                "kind": "Comparison",
                "reference": "Simple interest is P x r x t and grows linearly; compound interest also earns interest on past interest.",
                "key_facts": ["simple", "compound", "interest on"],
            },
            {
                "q": "Why does a longer loan tenure cost more overall even though the EMI is lower?",
                "kind": "Why",
                "reference": "Interest accrues over more months, so total interest paid rises even though each EMI is smaller.",
                "key_facts": ["total interest"],
            },
        ],
    },
    "climate": {
        "label": "Climate & Environment",
        "icon": "leaf",
        "blurb": "Paris Agreement, IPCC findings, CO2, India's targets, emissions",
        "docs": {
            "Climate science (IPCC)": [
                "The IPCC Sixth Assessment Report found global surface temperature in 2011-2020 was about 1.1 degrees C above 1850-1900, and that human activity caused this warming.",
                "Atmospheric CO2 at Mauna Loa averaged about 421 ppm in 2023, up from about 280 ppm before the industrial era.",
                "Methane traps far more heat than CO2 per tonne: its 100-year global warming potential is about 27 to 30 in the IPCC Sixth Assessment Report.",
            ],
            "Climate policy": [
                "The Paris Agreement (2015) aims to hold warming well below 2 degrees C above pre-industrial levels and to pursue efforts to limit it to 1.5 degrees C.",
                "At COP26 in 2021, India announced a net-zero target for 2070 and a goal of 500 GW of non-fossil electricity capacity by 2030.",
            ],
            "Energy and emissions": [
                "India's grid electricity emits about 0.7 kg of CO2 per kWh (the Central Electricity Authority puts the grid factor at about 0.71).",
                "Typical commercial solar panels convert about 18-23% of sunlight into electricity.",
                "LED bulbs use about 75% less energy than incandescent bulbs for the same light output.",
            ],
        },
        "samples": [
            {
                "q": "A household uses 250 kWh of electricity a month. How much CO2 does it emit in 12 months on India's grid?",
                "kind": "Calculation",
                "reference": "250 x 12 x 0.7 = about 2,100 kg (about 2.1 tonnes) of CO2; with the CEA factor of 0.71 it is about 2,130 kg.",
                "key_facts": ["2100|2130|2.1 t|2.13 t"],
            },
            {
                "q": "What are the temperature goals of the Paris Agreement?",
                "kind": "Factual",
                "reference": "Well below 2 degrees C above pre-industrial levels, pursuing 1.5 degrees C.",
                "key_facts": ["2 degree|2°|2 °|below 2", "1.5"],
            },
            {
                "q": "Why is methane a bigger concern than CO2 per tonne?",
                "kind": "Why",
                "reference": "Methane's 100-year global warming potential is about 27-30 times that of CO2 per tonne.",
                "key_facts": ["27|28|29|30"],
            },
            {
                "q": "What climate targets did India announce at COP26?",
                "kind": "Factual",
                "reference": "Net zero by 2070 and 500 GW of non-fossil capacity by 2030.",
                "key_facts": ["2070", "500"],
            },
        ],
    },
}


def public_domains() -> list[dict[str, Any]]:
    """The domain list the dashboard shows: no passages, just labels and samples."""
    return [
        {
            "id": k,
            "label": d["label"],
            "icon": d["icon"],
            "blurb": d["blurb"],
            "n_docs": len(d["docs"]),
            "n_passages": sum(len(p) for p in d["docs"].values()),
            "samples": d["samples"],
        }
        for k, d in DOMAINS.items()
    ]
