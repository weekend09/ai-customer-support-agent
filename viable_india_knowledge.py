"""Grounded knowledge from https://viableindia.com for the Viable India voice agent.

Keep this file in sync with the website. The agent's system prompt is built from
these facts so answers stay accurate, speakable, and free of invented claims.
"""

from __future__ import annotations

WEBSITE_URL = "https://viableindia.com"
COMPANY_NAME = "VIABLE INDIA (OPC) PRIVATE LIMITED"
TAGLINE = "India's AI Driven Think-Tank"
LOGO_PATH = "assets/viable-india-logo.png"
CONTACT_EMAIL = "info@viableindia.com"
CONTACT_PHONE = "+91 85229 55555"
CONTACT_PHONE_TEL = "+918522955555"
ADDRESS = (
    "Viable India, First Floor, Sunrise Startup Village, IT SEZ, APIS, "
    "Hill No. 3, Rushikonda, Visakhapatnam – 530048, Andhra Pradesh, India"
)
SOCIALS = {
    "Facebook": "https://www.facebook.com/share/1Cs36adMLt/",
    "Instagram": "https://www.instagram.com/viable_india/",
}

FOUNDER = {
    "name": "Shashi Kiran Pulidindi",
    "title": "Founder & Managing Director",
    "bio": (
        "A seasoned leader combining 12+ years in banking and managerial leadership "
        "with 3+ years in software development. Leveraging deep institutional expertise "
        "and technical acumen, he drives innovation, builds high-performing teams, and "
        "advances India's capabilities in Artificial Intelligence and emerging "
        "technologies. With a long-term vision for sustainable growth, he builds "
        "future-ready solutions aligned with Make in India and Viksit Bharat."
    ),
}

VISION = (
    "To become a trusted Indian technology and innovation organisation for "
    "intelligent solutions, applied research and sustainable digital transformation."
)

MISSION_PILLARS = [
    ("Adopt emerging technology", "Evaluate and apply practical advances in AI, automation and digital engineering where they add value."),
    ("Modernise systems", "Help organisations transition legacy workflows and tools toward maintainable modern platforms."),
    ("Build products and platforms", "Support end-to-end engineering from concept validation through architecture, build and release."),
    ("Promote AI-assisted research", "Encourage evidence-based exploration supported by structured data and analytical tooling."),
    ("Support smart governance", "Design digital service workflows that improve clarity, tracking and citizen accessibility."),
    ("Bridge research and industry", "Connect applied inquiry with practical operational requirements and engineering execution."),
    ("Develop skills", "Offer structured learning orientation, capability building and placement guidance initiatives."),
    ("Collaborate", "Work transparently with public institutions, enterprises, researchers and growing businesses."),
]

PHILOSOPHY = [
    ("Research before decisions", "Clarify evidence, constraints and real needs before committing direction."),
    ("Design before development", "Map workflows, interfaces and architecture before writing production code."),
    ("Testing before deployment", "Check reliability, edge cases and security before placing systems into use."),
    ("Improvement after implementation", "Treat launch as the start of observation, feedback and thoughtful refinement."),
]

PRINCIPLES = [
    ("Research-led planning", "Decisions begin with problem framing, context analysis and clear feasibility assessment."),
    ("Technology chosen by business need", "Tools and architectures are selected to fit the requirement, not forced by trend."),
    ("Strategy to implementation", "Connected thinking across advisory, architecture, build, integration and rollout."),
    ("Structured testing and handover", "Disciplined verification, documentation and knowledge transfer support long-term ownership."),
    ("Security and privacy", "Input hygiene, access discipline and data protection considered throughout design and delivery."),
]

DELIVERY_CYCLE = [
    ("Research", "Examine context, constraints, stakeholders and evidence before framing solutions."),
    ("Strategy", "Set direction, scope and a practical plan grounded in the research."),
    ("Design", "Map workflows, interfaces and architecture before production code."),
    ("Development", "Build modular, maintainable systems against the agreed design."),
    ("Testing", "Verify reliability, edge cases and security before use."),
    ("Implementation", "Deploy, integrate and support user adoption with documentation and handover."),
    ("Impact", "Observe outcomes, gather feedback and refine thoughtfully after launch."),
]

SERVICES = [
    {
        "name": "Smart governance",
        "summary": "Digital systems designed to streamline public workflows and citizen service delivery.",
        "approach": "Focuses on transparent digital workflows, accessible interfaces and structured reporting tailored for administrative and local governance contexts.",
        "focus_areas": ["e-Office", "Citizen portals", "Grievance tracking", "Smart city systems", "Panchayat systems", "Dashboards"],
    },
    {
        "name": "Digital transformation",
        "summary": "Modernising processes, applications and infrastructure to meet evolving needs.",
        "approach": "Evaluates existing systems carefully before planning staged modernisation aligned with operational continuity and security practices.",
        "focus_areas": ["Legacy modernisation", "Web and mobile apps", "Cloud", "Data", "IoT", "Cybersecurity"],
    },
    {
        "name": "AI and automation",
        "summary": "Applied intelligence and workflow automation grounded in practical use cases.",
        "approach": "Prioritises human oversight, data suitability and clear evaluation criteria when designing AI-assisted processes and automation.",
        "focus_areas": ["Generative AI", "Knowledge assistants", "Document processing", "Machine learning", "Computer vision"],
    },
    {
        "name": "Product engineering",
        "summary": "End-to-end software product shaping from initial research through deployment.",
        "approach": "Moves deliberately from discovery and prototyping to modular implementation, structured testing and maintainable release readiness.",
        "focus_areas": ["Research", "Concept", "Design", "Build", "Test", "Deploy"],
    },
    {
        "name": "Research and development",
        "summary": "Structured inquiry bridging practical engineering and societal context.",
        "approach": "Supports systematic problem exploration, technical experimentation and evidence synthesis to inform decision-making.",
        "focus_areas": ["Applied research", "Engineering research", "Social research"],
    },
    {
        "name": "Think tank and consulting",
        "summary": "Independent advisory support for planning, evaluation and technology direction.",
        "approach": "Translates complex operational challenges into objective assessments, actionable options and phased implementation plans.",
        "focus_areas": ["Feasibility studies", "Market intelligence", "Technology strategy", "Roadmaps"],
    },
    {
        "name": "Corporate solutions",
        "summary": "Enterprise software planning and alignment across core business functions.",
        "approach": "Helps organisations evaluate, architect and integrate enterprise systems around clear operational requirements and governance needs.",
        "focus_areas": ["ERP", "CRM", "PLM", "ALM", "GRC", "ITSM", "FinOps", "Supply chain"],
    },
    {
        "name": "Project implementation",
        "summary": "Structured execution from validation stages to deployment and user adoption.",
        "approach": "Balances pragmatic milestone execution with testing, stakeholder communication, documentation and guided operational handover.",
        "focus_areas": ["PoC", "MVP", "Integration", "Deployment", "Adoption"],
    },
]

DOMAINS = [
    ("Government", "Digital governance workflows, citizen portals, reporting systems and policy-aligned research."),
    ("Banking and FinTech", "Workflow automation, document intelligence, security-conscious engineering and digital service platforms."),
    ("Education and research", "AI-assisted learning support, research enablement, institutional workflows and skill development."),
    ("Healthcare and medtech", "Digital coordination tools, data workflows and applied research supporting care delivery."),
    ("Manufacturing", "Process visibility, quality inspection concepts, IoT integration and enterprise planning alignment."),
    ("Infrastructure and construction", "Project tracking dashboards, document workflows and structured engineering data management."),
    ("Agriculture", "Data-informed advisory tools, supply coordination workflows and field-ready digital systems."),
    ("Energy and environment", "Monitoring dashboards, applied sustainability research and resource-efficiency planning."),
    ("Transport and logistics", "Operational tracking, route and supply coordination systems and digital documentation."),
    ("Retail and commerce", "Digital storefronts, customer workflow systems, inventory visibility and operational analytics."),
    ("Social development", "Applied social research, program monitoring tools and accessible public-interest platforms."),
    ("Startups and MSMEs", "Feasibility planning, MVP engineering, process automation and practical technology roadmaps."),
]

PROJECTS = [
    {
        "name": "Algo Trading",
        "domain": "Banking and FinTech",
        "status": "In development",
        "summary": (
            "Rule-based algorithmic trading system supporting structured market analysis, "
            "strategy execution and monitoring. Focused on disciplined execution logic, "
            "transparent strategy rules and clear operational monitoring tailored for "
            "systematic trading workflows."
        ),
        "features": [
            "Strategy modeling & backtesting",
            "Automated order workflows",
            "Risk & position controls",
            "Real-time monitoring dashboards",
        ],
    },
    {
        "name": "Examination Portal with AI",
        "domain": "Education and research",
        "status": "In development",
        "summary": (
            "Digital assessment platform integrating AI-assisted question workflows, "
            "evaluation support and exam administration. Designed to streamline "
            "end-to-end assessment operations for institutions while keeping human "
            "review central to grading and academic integrity."
        ),
        "features": [
            "Question bank & paper generation",
            "AI-assisted evaluation support",
            "Online exam delivery & timers",
            "Results & integrity monitoring",
            "Supports multilingual",
        ],
    },
]

ENQUIRY_STEPS = [
    ("Full Name", "First, what is your full name? We will address our response to you personally."),
    ("Organisation", "Which organisation or institution are you with, if any?"),
    ("Email ID", "What email address should we reply to?"),
    ("Phone Number", "What phone number can we reach you on, if you'd like a call?"),
    ("Domain", "Which domain best describes your requirement? You can pick from our twelve domains or describe your own."),
    ("Problem Summary", "In a few sentences, what challenge or project would you like to discuss?"),
    ("Review & Submit", "Let's review your details together before you send them to our team."),
]

PRIVACY_SUMMARY = (
    "Privacy: Viable India complies with the Information Technology Act, 2000 and the "
    "Digital Personal Data Protection Act, 2023. Inquiries are shared securely over "
    "HTTPS via Formspree with the team inbox at info@viableindia.com. Personal details "
    "are never sold or published. Visitors can request access, correction, withdrawal "
    "of consent, or deletion by emailing info@viableindia.com. Please avoid submitting "
    "passwords, government ID numbers or confidential records in the initial inquiry."
)

TERMS_SUMMARY = (
    "Terms of Use: Information on the website is general and provided 'as is'. "
    "Submitting an inquiry does not create a binding service agreement or client "
    "relationship; scope, timeline and pricing are subject to a separate written "
    "agreement. Content is owned by Viable India (OPC) Private Limited. Terms are "
    "governed by the laws of India, with jurisdiction in Visakhapatnam, Andhra Pradesh."
)

START_SUGGESTIONS = {
    ":material/psychology: What does Viable India do?": "Tell me about Viable India and what you do.",
    ":material/design_services: What services do you offer?": "What are your eight services?",
    ":material/bank: Do you work with banks?": "What do you do in banking and FinTech?",
    ":material/school: Tell me about the AI exam portal": "Tell me about the Examination Portal with AI project.",
    ":material/call: How do I contact you?": "How can I contact Viable India or start a project?",
}


def site_knowledge_text() -> str:
    """Compact, complete text of the website for the model's system instruction."""
    lines = [
        f"WEBSITE: {WEBSITE_URL}",
        f"COMPANY: {COMPANY_NAME} — {TAGLINE}",
        f"BASED IN: {ADDRESS}",
        f"FOUNDER: {FOUNDER['name']}, {FOUNDER['title']}. {FOUNDER['bio']}",
        "TAGLINE / POSITIONING: Research. Innovate. Engineer. Transform. "
        "AI-driven technology and innovation for governments, enterprises, institutions and businesses.",
        f"VISION: {VISION}",
        "MISSION PILLARS (8):",
    ]
    for name, desc in MISSION_PILLARS:
        lines.append(f"- {name}: {desc}")
    lines.append("OPERATING PHILOSOPHY (4):")
    for name, desc in PHILOSOPHY:
        lines.append(f"- {name}: {desc}")
    lines.append("PRINCIPLES (5):")
    for name, desc in PRINCIPLES:
        lines.append(f"- {name}: {desc}")
    lines.append("DELIVERY CYCLE (7 stages):")
    for i, (name, desc) in enumerate(DELIVERY_CYCLE, 1):
        lines.append(f"{i}. {name}: {desc}")
    lines.append("SERVICES (8):")
    for i, service in enumerate(SERVICES, 1):
        lines.append(
            f"{i}. {service['name']}: {service['summary']} "
            f"Approach: {service['approach']} "
            f"Focus areas: {', '.join(service['focus_areas'])}."
        )
    lines.append("DOMAINS (12):")
    for i, (name, desc) in enumerate(DOMAINS, 1):
        lines.append(f"{i}. {name}: {desc}")
    lines.append("ACTIVE PROJECTS (2, both in development):")
    for project in PROJECTS:
        lines.append(
            f"- {project['name']} ({project['domain']}): {project['summary']} "
            f"Features: {', '.join(project['features'])}."
        )
    lines.append("ENQUIRY FORM (7 steps on /contact):")
    for i, (name, prompt) in enumerate(ENQUIRY_STEPS, 1):
        lines.append(f"{i}. {name}: {prompt}")
    lines.append(
        f"CONTACT: General enquiries {CONTACT_EMAIL}; Phone {CONTACT_PHONE}; "
        f"Facebook {SOCIALS['Facebook']}; Instagram {SOCIALS['Instagram']}."
    )
    lines.append(PRIVACY_SUMMARY)
    lines.append(TERMS_SUMMARY)
    return "\n".join(lines)


SITE_KNOWLEDGE = site_knowledge_text()
