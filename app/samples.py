"""Curated sample job postings from the held-out test split for quick testing in the Streamlit demo."""

from __future__ import annotations

from typing import Dict, Any

EMPTY_SAMPLE: Dict[str, Any] = {
    "title": "",
    "company_profile": "",
    "description": "",
    "requirements": "",
    "benefits": "",
    "salary_range": "",
    "location": "",
    "department": "",
    "employment_type": "Unknown",
    "required_experience": "Unknown",
    "required_education": "Unknown",
    "industry": "Unknown",
    "function": "Unknown",
    "has_company_logo": None,
    "telecommuting": None,
    "has_questions": None,
}

SAMPLE_POSTINGS: Dict[str, Dict[str, Any]] = {
    "-- Nhập thủ công (Trống) --": dict(EMPTY_SAMPLE),
    "Real #1 — Front End Developer (BlueLine Grid, NYC)": {
        "title": "Front End Developer",
        "location": "US, NY, New York",
        "department": "User Experience",
        "salary_range": "85-140",
        "company_profile": (
            "BlueLine Grid is transforming government communications. At a time when government employees "
            "are increasingly being asked to use their personal mobile devices for work, BlueLine Grid allows "
            "users to find each other by area, agency, proximity or specialty and connect and collaborate "
            "one-to-one or in groups. There are 22 million public employees in the U.S (15% of the total "
            "workforce) yet there is no comprehensive registry and no simple way for them to connect. "
            "BlueLine Grid is the first company to go Over-The-Top with free, simple connection tools in the "
            "mobile government space that integrate unified communication capabilities with a comprehensive "
            "and pre-populated directory of the U.S. public workforce."
        ),
        "description": (
            "This is a full time, on-location position in New York City. Please no recruiters. "
            "Bratton Technologies, a venture-backed startup seeks a Front End Developer to join our UX Team "
            "in creating responsive and elegant web UI's for products and prototypes for our innovative "
            "professional network for law enforcement called BlueLine. We're looking for a detail-oriented "
            "critical thinker - a problem solver who communicates and collaborates effortlessly. This is an "
            "incredible opportunity to join our small, growing team in the transformation of police "
            "collaboration in the United States and throughout the world. You'll report to the Chief "
            "Experience Officer, but work with the entire team. Salary is commensurate with capabilities and experience."
        ),
        "requirements": (
            "Expertise in current full stack web development technologies (HTML5, CSS, jQuery, Sass, etc.). "
            "4 years relevant work experience, including demonstrated experience in designing usable web-based "
            "interfaces. Strong visual and interactive design skills -- a clear grasp of typography, layout, "
            "color, motion, and behavior. Familiarity with collaborative tools (GitHub, StackOverflow, JIRA, "
            "Confluence, etc.). Ability to write, reverse engineer, replicate, recombine, invent and hack "
            "front-end code solutions that balance speed of delivery with bulletproof performance. Links to "
            "active GitHub and/or StackOverflow profiles (Please share links). Awareness of emerging trends "
            "in front end web development and design."
        ),
        "benefits": "Full health, vision, dental. No vacation policy. Beer on tap!",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_questions": 1,
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Unspecified",
        "industry": "Internet",
        "function": "Design",
    },
    "Real #2 — iOS/Mobile Developers (Vend, Auckland)": {
        "title": "iOS/Mobile Developers",
        "location": "NZ, N, Auckland",
        "department": "Engineering",
        "salary_range": "",
        "company_profile": (
            "Vend is looking for some awesome new talent to come join us. You'll be working in an awesome team "
            "doing awesome things, and generally being awesome. Learn about us on our blog, or meet the team "
            "on Twitter, Facebook, LinkedIn. Awesome Space: Our brand new Auckland office space is located on "
            "Nuffield Street in Newmarket, surrounded by our customers and the industry we love. It is huge, "
            "open, and shiny new with great meeting room spaces, casual working environments and plenty of "
            "space to host awesome events. Our Melbourne, Toronto, and San Francisco offices are located right "
            "in the heart of retail and tech scenes. We are a hard working professional team looking for people "
            "who thrive in a collaborative open environment."
        ),
        "description": (
            "Who are we? Vend is an award winning web based point of sale software for retail. We're chucking "
            "out crusty old cash registers and replacing them with iPads, touch screens and beautiful software, "
            "all of this to make life easier for our retailers. Vend is a fast-growing tech start-up, since "
            "launching in 2010 we've now got 10,000+ customers all over the world and have more than 100 "
            "employees. In case you're interested in our tech stack we use Capistrano, Redis, Git / Github, "
            "Vagrant, Jenkins, Puppet."
        ),
        "requirements": (
            "We want to hear from you if: You have experience writing beautiful, fast Objective-C to a high "
            "standard, in a timely and scalable way that improves the code-base of our mobile products in "
            "meaningful ways. You have experience successfully deploying apps to the app store. Plenty of "
            "experience working with RESTful web services is essential. You ideally have experience with "
            "automated testing in a commercial Objective-C development environment."
        ),
        "benefits": "",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_questions": 1,
        "employment_type": "Full-time",
        "required_experience": "Associate",
        "required_education": "Unknown",
        "industry": "Computer Software",
        "function": "Engineering",
    },
    "Fake #1 — Home Based Payroll Typist / Data Entry Clerks": {
        "title": "Home Based Payroll Typist/Data Entry Clerks Positions Available",
        "location": "US, NY, Accord",
        "department": "Clerical",
        "salary_range": "",
        "company_profile": "",
        "description": (
            "We have several openings available in this area earning $1000.00-$2500.00 per week. "
            "We are seeking only honest, self-motivated people with a desire to work in the home typing "
            "and data entry field, from the comfort of their own homes. The preferred applicants should be "
            "at least 18 years old with Internet access. No experience is needed. However the following skills "
            "are desirable:"
        ),
        "requirements": "Basic computer and typing skills, ability to spell and print neatly, ability to follow directions.",
        "benefits": (
            "All you need is access to the Internet and you can participate. This is an entry level position "
            "and we offer full online training. You do NOT need any special skills to get started. Earn as much "
            "as you can from the comfort of your home typing and doing data entry. Complete Training provided "
            "before you start working and it's easy to start! POSITIONS ARE STILL AVAILABLE - GET STARTED RIGHT NOW. "
            "Apply at: #EMAIL_c9b5d8a60f3d80be13dd02ffe5d212c047b92ba679c296dfae7c102952fbb534#"
        ),
        "telecommuting": 0,
        "has_company_logo": 0,
        "has_questions": 0,
        "employment_type": "Unknown",
        "required_experience": "Unknown",
        "required_education": "Unknown",
        "industry": "Unknown",
        "function": "Unknown",
    },
    "Fake #2 — Cruise Staff Wanted *URGENT*": {
        "title": "Cruise Staff Wanted *URGENT*",
        "location": "US, NY, MANHATTAN",
        "department": "",
        "salary_range": "",
        "company_profile": "",
        "description": (
            "6* Ultra Luxury American Cruise Company is urgently looking for the following positions: "
            "Hospitality - For the many Bars & Restaurants on board. Retail - For the Duty FREE Shops & "
            "Boutiques on board. Housekeeping - For the Housekeeping & Cleaning jobs. Office Admin - For the "
            "Front desk & Tour booking jobs. Other Positions - DJ's, Security Staff, Photographers & Nannies. "
            "Vessel type or operation: 6* Ultra Luxury Cruise. Rotation is 4 months on 2 months off. Great Salary "
            "in Euros (TAX FREE). Pay is discussed via communication after full application process. "
            "If you are looking for a new adventure.. APPLY TODAY! Please send your resume to: "
            "#EMAIL_6e824a2834da27298c6d199e4d1829b32ca54fc0bacb0acf6d748f04fc69953b# (copy & paste this e-mail address). "
            "We will contact you shortly after within 24 hours."
        ),
        "requirements": "Certification & Experience: Previous experience (not Required). Good English speaker, Some Customer Service Skills, wanting to learn & work.",
        "benefits": "On board en suite accommodation and food, Medical cover for duration of contract, world work visa, free wifi, TAX FREE Salary & more!",
        "telecommuting": 0,
        "has_company_logo": 0,
        "has_questions": 0,
        "employment_type": "Full-time",
        "required_experience": "Unknown",
        "required_education": "Unknown",
        "industry": "Leisure, Travel & Tourism",
        "function": "Unknown",
    },
    "Fake #3 — Typist / Data Processing Clerical (Work From Home)": {
        "title": "Typist / Data Processing Clerical",
        "location": "US, CA, Anaheim",
        "department": "",
        "salary_range": "",
        "company_profile": "",
        "description": (
            "We are seeking individuals to be connected with companies who are hiring employees directly to "
            "work from their homes. You will find both full-time and part-time opportunities in a variety of "
            "career fields including but not limited to: data entry, customer support, billing, typing, and "
            "administrative. These positions guarantee wages ranging from $12 per hour up to six figure salary. "
            "This includes bonuses, benefits, and flexibility over your work schedule. Legitimate work from home "
            "jobs are going to require that you have skills relevant to the position you're applying for. "
            "Training is provided based on the position."
        ),
        "requirements": "Home Office Supplies, Computer with internet access, Quiet work area away from distractions, Must be able to work independently and get the job done with little guidance.",
        "benefits": "",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_questions": 0,
        "employment_type": "Unknown",
        "required_experience": "Entry level",
        "required_education": "Some High School Coursework",
        "industry": "Unknown",
        "function": "Administrative",
    },
}
