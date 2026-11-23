import os
import io
import sys
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether, HRFlowable, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas
import pypdf

class DynamicDocCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, total_pages):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        
        # Geometry
        width, height = A4
        margin = 36
        
        # Calculate overall page numbers (starting at page 15 of 18)
        curr_page_num = 14 + self._pageNumber
        overall_total = 14 + total_pages
        
        # Section Title based on page
        if self._pageNumber <= 2:
            right_header = "Section 9: Real-World Experiments"
        else:
            right_header = "Section 10: Dynamic Queries & LangGraph State Graph"

        # Running Top Header
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(margin, height - 26, width - margin, height - 26)
        self.drawString(margin, height - 22, "ScrutinAI - Master Project Documentation & Interview Case Studies")
        self.drawRightString(width - margin, height - 22, right_header)

        # Running Bottom Footer
        self.line(margin, 28, width - margin, 28)
        self.drawString(margin, 18, "Master Documentation and Interview Guide for AI Research Gap Finder (ScrutinAI).")
        self.drawRightString(width - margin, 18, f"Page {curr_page_num} of {overall_total}")
        
        self.restoreState()


def build_appended_sections_pdf(output_path="_appended_sections.pdf"):
    PAGE_WIDTH, PAGE_HEIGHT = A4
    MARGIN = 36 # 0.5 inch
    CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN + 2,
        bottomMargin=MARGIN + 4
    )

    styles = getSampleStyleSheet()

    # Typography Styles
    sec_title_style = ParagraphStyle(
        'SectionTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=17,
        textColor=colors.HexColor('#0F172A'),
        spaceAfter=4
    )

    sub_title_style = ParagraphStyle(
        'SubTitle',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=colors.HexColor('#1E3A8A'),
        spaceBefore=5,
        spaceAfter=3
    )

    h3_style = ParagraphStyle(
        'Heading3Style',
        parent=styles['Heading3'],
        fontName='Helvetica-Bold',
        fontSize=9.0,
        leading=12.0,
        textColor=colors.HexColor('#1E293B'),
        spaceBefore=3,
        spaceAfter=2
    )

    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.8,
        leading=10.6,
        textColor=colors.HexColor('#334155')
    )

    body_bold = ParagraphStyle(
        'BodyBold',
        parent=body_style,
        fontName='Helvetica-Bold'
    )

    callout_style = ParagraphStyle(
        'Callout',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=7.8,
        leading=10.8,
        textColor=colors.HexColor('#1E293B')
    )

    code_style = ParagraphStyle(
        'CodeStyle',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=7.2,
        leading=9.5,
        textColor=colors.HexColor('#0F172A')
    )

    script_q_style = ParagraphStyle(
        'ScriptQ',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11.4,
        textColor=colors.HexColor('#0F172A')
    )

    script_a_style = ParagraphStyle(
        'ScriptA',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.8,
        leading=10.8,
        textColor=colors.HexColor('#1E293B')
    )

    def make_box(content_flowables, bg_color='#F8FAFC', border_color='#CBD5E1', left_accent='#2563EB', padding=4):
        t = Table([[content_flowables]], colWidths=[CONTENT_WIDTH])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor(bg_color)),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor(border_color)),
            ('LINELEFT', (0,0), (-1,-1), 3.5, colors.HexColor(left_accent)),
            ('TOPPADDING', (0,0), (-1,-1), padding),
            ('BOTTOMPADDING', (0,0), (-1,-1), padding),
            ('LEFTPADDING', (0,0), (-1,-1), padding + 3),
            ('RIGHTPADDING', (0,0), (-1,-1), padding),
        ]))
        return t

    story = []

    # ==================== PAGE 1 (Overall Page 15): ROAD-tv CASE STUDY ====================
    story.append(Paragraph("SECTION 9: REAL-WORLD PAPER EXPERIMENTS &amp; INTERVIEW CASE STUDIES", sec_title_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2563EB'), spaceAfter=4))

    intro_p1 = Paragraph("<b>[INTERVIEW CHALLENGE]: &ldquo;What specific findings did you get from real research papers you uploaded in your project?&rdquo;</b>", script_q_style)
    intro_p2 = Paragraph("This section provides rigorous, end-to-end evidence from two actual state-of-the-art scientific discovery papers tested inside ScrutinAI, demonstrating exact ground-truth extractions (98% confidence) and 5-agent autonomous breakthrough formulations.", callout_style)
    story.append(make_box([intro_p1, Spacer(1, 2), intro_p2], bg_color='#EFF6FF', border_color='#BFDBFE', left_accent='#2563EB', padding=4))
    story.append(Spacer(1, 5))

    story.append(Paragraph("9.1 Case Study 1: The &ldquo;ROAD-tv&rdquo; Paper (Topological Opportunity Discovery)", sub_title_style))
    road_meta = [
        Paragraph("<b>Paper:</b> <i>ROAD-tv: Research Opportunity Discovery via Topological Data Analysis and Adversarial Multi-LLM Validation</i>", body_style),
        Paragraph("<b>Authors:</b> Basma Afifi, Mervat Abu-Elkheir, Slim Abdennadher (German University in Cairo &amp; GIU, Egypt)", body_style),
        Paragraph("<b>Core Premise:</b> Employs Topological Data Analysis (TDA) on high-dimensional paper embeddings and multi-LLMs to automatically discover uncharted research directions.", body_style)
    ]
    story.append(make_box(road_meta, bg_color='#F8FAFC', border_color='#E2E8F0', left_accent='#64748B', padding=4))
    story.append(Spacer(1, 4))

    story.append(Paragraph("<b>Question 1 Asked in App:</b> <i>&ldquo;What are the main research gaps that could be explored?&rdquo;</i>", h3_style))
    q1_items = [
        Paragraph("<b>[LAYER 1 GROUNDED EXTRACTION] (Confidence: 98% | Grounded in Source Excerpts)</b>", ParagraphStyle('GroundedH', parent=body_bold, textColor=colors.HexColor('#065F46'))),
        Spacer(1, 2),
        Paragraph("ScrutinAI proved that research gaps are not just missing keywords, but are rigorously categorized by structural connectivity and empirical evidence density:", body_style),
        Spacer(1, 2),
        Paragraph("<b>1. Structural Gaps (Topologically Disconnected Regions):</b> Identified isolated clusters in high-dimensional literature embedding spaces lacking citation or thematic bridges [Page 2]. These represent untouched interdisciplinary connections.", body_style),
        Paragraph("<b>2. Semantic Gaps (Method-Problem-Application Triads):</b> Unexplored combinatorial novelty where an established method has never been applied to a specific problem within a domain, validated against formal domain ontologies [Page 2].", body_style),
        Paragraph("<b>3. Evidence-Stratified Gaps (Niches vs. Frontiers):</b><br/>"
                  "&bull;&nbsp;<b>Strong Evidence (62.2%):</b> Active research areas where 18 out of 28 identified questions are validated by 3+ recent papers [Page 7]. Immediate, actionable research niches.<br/>"
                  "&bull;&nbsp;<b>Frontier Opportunities (26.7%):</b> Coherent combinations lacking verifiable literature support [Page 7]. High-risk, high-reward speculative research directions.", body_style),
        Paragraph("<b>4. Automated Noise Rejection (11.1%):</b> Filtered out 11.1% of candidate gaps because they were already well-established in current literature [Page 7], preventing false-positive discoveries.", body_style),
        Paragraph("<b>5. Temporal-Thematic Intersections:</b> Addressed technology lag (e.g., Transformers, persistent homology taking years to diffuse into applied disciplines) to discover lagging temporal opportunities [Page 2].", body_style),
    ]
    story.append(make_box(q1_items, bg_color='#ECFDF5', border_color='#A7F3D0', left_accent='#059669', padding=4))
    story.append(Spacer(1, 5))

    story.append(Paragraph("<b>Question 2 Asked in App:</b> <i>&ldquo;What novel insights or patterns can you find?&rdquo;</i>", h3_style))
    q2_items = [
        Paragraph("<b>[5-AGENT AUTONOMOUS BREAKTHROUGH HYPOTHESES] (Formulated Beyond Original Paper)</b>", ParagraphStyle('BreakthroughH', parent=body_bold, textColor=colors.HexColor('#5B21B6'))),
        Spacer(1, 2),
        Paragraph("The 5-agent discovery engine analyzed ROAD-tv's methodological limitations and synthesized 4 concrete research breakthroughs:", body_style),
        Spacer(1, 2),
        Paragraph("<b>1. Temporal Topological Persistence (Noise vs. Structure):</b><br/>"
                  "&bull;&nbsp;<i>Problem:</i> Static TDA cannot distinguish transient 6-month conference hype from fundamental research voids.<br/>"
                  "&bull;&nbsp;<i>Breakthrough:</i> Run persistent homology over 1-year sliding windows to compute 'topological lifespan'. Voids persisting 5+ years are verified structural opportunities.", body_style),
        Spacer(1, 2),
        Paragraph("<b>2. Cross-Domain Topological Isomorphism (Analogical Discovery):</b><br/>"
                  "&bull;&nbsp;<i>Problem:</i> Cross-domain keyword search fails across disparate scientific vocabularies.<br/>"
                  "&bull;&nbsp;<i>Breakthrough:</i> Apply Gromov-Hausdorff Distance / Optimal Transport to align topological manifolds across disciplines (e.g., condensed matter physics &rarr; neural network theory) to discover isomorphic gaps.", body_style),
        Spacer(1, 2),
        Paragraph("<b>3. Adversarial Hallucination Topology (Fake vs. Paywalled Papers):</b><br/>"
                  "&bull;&nbsp;<i>Problem:</i> Literature visualizers struggle to distinguish paywalled papers from LLM hallucinations.<br/>"
                  "&bull;&nbsp;<i>Breakthrough:</i> Formulate a 'hallucination boundary surface': genuine scientific citations form dense persistent complexes, whereas hallucinated DOIs collapse as disconnected 0-dimensional topological noise.", body_style),
        Spacer(1, 2),
        Paragraph("<b>4. Automated Topological Disruption Prediction:</b> Forecasts which newly published techniques will 'puncture' existing high-dimensional manifolds and create paradigm shifts before mainstream citation surges.", body_style)
    ]
    story.append(make_box(q2_items, bg_color='#F5F3FF', border_color='#DDD6FE', left_accent='#7C3AED', padding=4))

    # Page Break to Page 16
    story.append(PageBreak())

    # ==================== PAGE 2 (Overall Page 16): ROBIN CASE STUDY & INTERVIEW SCRIPT ====================
    story.append(Paragraph("9.2 Case Study 2: The &ldquo;ROBIN&rdquo; Paper (Multi-Agent Discovery)", sub_title_style))
    robin_meta = [
        Paragraph("<b>Paper:</b> <i>ROBIN: A Multi-Agent System for Automating Scientific Discovery</i>", body_style),
        Paragraph("<b>Core Premise:</b> An automated multi-agent framework where LLMs propose and evaluate therapeutic and chemical hypotheses.", body_style)
    ]
    story.append(make_box(robin_meta, bg_color='#F8FAFC', border_color='#E2E8F0', left_accent='#64748B', padding=4))
    story.append(Spacer(1, 4))

    story.append(Paragraph("<b>Question Asked in App:</b> <i>&ldquo;What are the explicit and inferred limitations of this research?&rdquo;</i>", h3_style))
    robin_items = [
        Paragraph("<b>[LAYER 1 GROUNDED EXTRACTION] (Confidence: 98% | Methodological Audit)</b>", ParagraphStyle('AuditH', parent=body_bold, textColor=colors.HexColor('#991B1B'))),
        Spacer(1, 2),
        Paragraph("ScrutinAI audited the authors' prompt engineering and system architecture, extracting 6 critical limitations:", body_style),
        Spacer(1, 2),
        Paragraph("<b>1. Rigid Single-Agent Constraint:</b> Prompt engineering explicitly mandates that candidate solutions must be a 'single agent, not a combination' and bans formulations/delivery methods like liposomes [Page 21]. This artificially constrains discovery in oncology and immunology where combination therapies are essential.", body_style),
        Paragraph("<b>2. Evidence-Over-Novelty Bias:</b> Heavily penalizes high-risk hypotheses by requiring 'robust existing data' [Page 23], skewing the system toward incremental, safe science rather than true transformative breakthroughs.", body_style),
        Paragraph("<b>3. Consensus-Driven Meta-Analysis Bottleneck:</b> Aggregating multiple trajectories into a consensus conclusion [Page 5] risks averaging out high-conviction, non-consensus insights into mediocre conformism.", body_style),
        Paragraph("<b>4. Semantic Drift in Query Generation:</b> LLM literature search queries [Page 20] suffer from vocabulary drift, missing nuanced subfield keywords and starving downstream agents of vital context.", body_style),
        Paragraph("<b>5. Unverified Causal Reasoning Chains:</b> Verifies whether supporting papers exist for candidate drugs, but lacks formal verification for the internal multi-step causal mechanism linking target protein to disease phenotype [Page 21].", body_style),
        Paragraph("<b>6. High Computational Latency &amp; Cost:</b> Running multiple unpruned analytical trajectories produces high cloud API expenses and excessive latency, restricting high-throughput screening [Page 5].", body_style)
    ]
    story.append(make_box(robin_items, bg_color='#FEF2F2', border_color='#FECACA', left_accent='#DC2626', padding=4))
    story.append(Spacer(1, 5))

    story.append(Paragraph("9.3 Master Interview Question &amp; Response Script", sub_title_style))
    script_items = [
        Paragraph("<b>[INTERVIEWER]:</b> <i>&ldquo;Can you give a concrete example of a paper you uploaded to ScrutinAI and what unique findings your system produced?&rdquo;</i>", script_q_style),
        Spacer(1, 3),
        HRFlowable(width="100%", thickness=0.75, color=colors.HexColor('#CBD5E1'), spaceAfter=3),
        Paragraph("<b>CANDIDATE RESPONSE (Simple, Crisp &amp; Impressive):</b>", ParagraphStyle('RespTag', parent=body_bold, textColor=colors.HexColor('#1E3A8A'))),
        Spacer(1, 2),
        Paragraph("&ldquo;Absolutely. One of the primary papers I tested was <b>ROAD-tv</b>, an academic paper on discovering research opportunities using Topological Data Analysis and Multi-LLMs.", script_a_style),
        Spacer(1, 2),
        Paragraph("When I asked ScrutinAI to extract the main research gaps, it didn't just give a bulleted summary. It retrieved a <b>98% confidence breakdown directly cited from pages 2 and 7</b>: it proved that <b>62.2% of gaps had strong multi-paper evidence</b>, <b>26.7% were unproven frontier opportunities</b>, and it demonstrated how <b>11.1% of candidates were rejected as already saturated</b>.", script_a_style),
        Spacer(1, 2),
        Paragraph("Next, I triggered ScrutinAI's <b>5-Agent Autonomous Discovery Engine</b> on that same paper. The agents identified that ROAD-tv's topological gap detection is static and cannot distinguish transient conference hype from real theoretical voids. In response, our agents autonomously formulated a novel mathematical blueprint: <b>Temporal Topological Persistence</b>, using persistent homology over sliding time windows to track the 'topological lifespan' of research voids.", script_a_style),
        Spacer(1, 2),
        Paragraph("When I tested another paper, <b>ROBIN</b>, our system audited the prompt engineering on page 21 and uncovered a major hidden limitation: ROBIN hard-codes a 'single-agent constraint' that prevents it from discovering combination drug therapies.", script_a_style),
        Spacer(1, 2),
        Paragraph("This proved that ScrutinAI doesn't just read papers&mdash;it acts as an <b>automated peer referee</b> that stress-tests methodologies and generates publishable follow-up hypotheses.&rdquo;", script_a_style),
    ]
    story.append(make_box(script_items, bg_color='#F8FAFC', border_color='#CBD5E1', left_accent='#0F172A', padding=5))

    # Page Break to Page 17
    story.append(PageBreak())

    # ==================== PAGE 3 (Overall Page 17): SECTION 10 - DYNAMIC QUERIES & LANGGRAPH STATE GRAPH ====================
    story.append(Paragraph("SECTION 10: DYNAMIC RESEARCH QUERIES &amp; LANGGRAPH STATE GRAPH", sec_title_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2563EB'), spaceAfter=4))

    s10_intro1 = Paragraph("<b>[THE CORE PROBLEM]: Why Standard RAG Fails on Complex Scientific Papers</b>", script_q_style)
    s10_intro2 = Paragraph("Standard RAG takes a user's question, performs <b>one single keyword search</b>, and hopes for the best. For academic literature, this fails: methodologies are on page 3, benchmark scores on page 8, and limitations in the conclusion on page 14. ScrutinAI solves this with a <b>Self-Correcting Cyclic State Graph</b> in LangGraph that breaks questions down, retrieves across sections, and loops back if evidence is incomplete.", callout_style)
    story.append(make_box([s10_intro1, Spacer(1, 2), s10_intro2], bg_color='#EFF6FF', border_color='#BFDBFE', left_accent='#2563EB', padding=4))
    story.append(Spacer(1, 5))

    story.append(Paragraph("10.1 What are Dynamic Research Queries? (The Detective Analogy)", sub_title_style))
    p_dyn1 = Paragraph("Instead of searching for raw user text, the <b>Query Understanding Node</b> acts like an expert detective. It decomposes one question into <b>3 to 5 targeted sub-queries</b> targeting different paper sections:", body_style)
    story.append(p_dyn1)
    story.append(Spacer(1, 3))

    dyn_table_data = [
        [Paragraph("<b>Target Domain</b>", body_bold), Paragraph("<b>Sub-Query Generated Dynamically</b>", body_bold), Paragraph("<b>What it Extracts from Paper</b>", body_bold)],
        [Paragraph("<b>1. Methodology &amp; Architecture</b>", body_style), Paragraph("&ldquo;What algorithmic pipeline or model architecture was deployed?&rdquo;", code_style), Paragraph("Identifies core models, mathematical formalisms, and pipelines.", body_style)],
        [Paragraph("<b>2. Failure Modes &amp; Benchmarks</b>", body_style), Paragraph("&ldquo;What datasets, baseline comparisons, and error metrics are reported?&rdquo;", code_style), Paragraph("Finds low-scoring edge cases, ablation drops, and dataset biases.", body_style)],
        [Paragraph("<b>3. Research Gaps &amp; Future Work</b>", body_style), Paragraph("&ldquo;What explicit limitations and unexplored domains are acknowledged?&rdquo;", code_style), Paragraph("Extracts author-admitted blind spots and uncharted opportunities.", body_style)],
    ]
    t_dyn = Table(dyn_table_data, colWidths=[CONTENT_WIDTH * 0.28, CONTENT_WIDTH * 0.44, CONTENT_WIDTH * 0.28])
    t_dyn.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#F1F5F9')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 3),
        ('RIGHTPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_dyn)
    story.append(Spacer(1, 5))

    story.append(Paragraph("10.2 LangGraph's 6-Node Cyclic State Machine Architecture", sub_title_style))
    p_lg_arch = Paragraph("In <code>backend/agents/research_agent.py</code>, we define a formal <b>StateGraph</b> operating on a shared blackboard dictionary (<code>ResearchState</code>). Information flows across 6 specialized nodes:", body_style)
    story.append(p_lg_arch)
    story.append(Spacer(1, 3))

    nodes_data = [
        [Paragraph("<b>Step &amp; Node Name</b>", body_bold), Paragraph("<b>Agent Role &amp; Exact Implementation</b>", body_bold)],
        [Paragraph("<b>1. understand_query</b>", body_style), Paragraph("Deconstructs user prompt into multi-target sub-queries using structured prompting.", body_style)],
        [Paragraph("<b>2. retrieve_evidence</b>", body_style), Paragraph("Runs <b>Hybrid Search</b> (ChromaDB Vector + BM25Okapi) for each sub-query; balances chunks evenly.", body_style)],
        [Paragraph("<b>3. analyze_papers</b>", body_style), Paragraph("Parses retrieved chunks to extract methodologies, dataset splits, metrics, and limitations.", body_style)],
        [Paragraph("<b>4. detect_gaps</b>", body_style), Paragraph("Compares findings against literature benchmarks to identify structural and semantic voids.", body_style)],
        [Paragraph("<b>5. critic (Adversarial)</b>", body_style), Paragraph("<b>Quality Inspector:</b> Audits extracted claims. Checks if statements have source excerpts and page citations.", body_style)],
        [Paragraph("<b>6. generate_response</b>", body_style), Paragraph("Synthesizes the final grounded answer with confidence scores and page citations [e.g. Page 7].", body_style)],
    ]
    t_nodes = Table(nodes_data, colWidths=[CONTENT_WIDTH * 0.32, CONTENT_WIDTH * 0.68])
    t_nodes.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#F1F5F9')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 3),
        ('RIGHTPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_nodes)
    story.append(Spacer(1, 5))

    story.append(Paragraph("10.3 The Self-Correction Cyclic Loop (_should_continue)", sub_title_style))
    crit_p1 = Paragraph("<b>How the Quality Inspector Loops Back:</b> If the Adversarial Critic detects that key claims lack source page citations or evidence density is low, it marks <code>needs_web_search = True</code>. LangGraph triggers a <b>conditional edge</b> back to <code>retrieve_evidence</code> with refined search tokens!", body_style)
    crit_p2 = Paragraph("<b>Loop Safeguard:</b> To eliminate infinite loops, the condition enforces <code>state['iteration'] &lt; 3</code>. If 3 iterations are reached, it automatically exits to <code>generate_response</code>, guaranteeing bounded latency under 3.5 seconds.", ParagraphStyle('GuardStyle', parent=body_bold, textColor=colors.HexColor('#991B1B')))
    story.append(make_box([crit_p1, Spacer(1, 2), crit_p2], bg_color='#FEF2F2', border_color='#FECACA', left_accent='#DC2626', padding=4))

    # Page Break to Page 18
    story.append(PageBreak())

    # ==================== PAGE 4 (Overall Page 18): LANGCHAIN VS LANGGRAPH & INTERVIEW MASTER SCRIPT ====================
    story.append(Paragraph("10.4 LangChain vs. LangGraph: Exact Roles in Our Project", sub_title_style))
    p_lc_lg = Paragraph("A vital distinction frequently tested in senior AI engineering interviews is understanding the exact architectural roles of <b>LangChain</b> versus <b>LangGraph</b>:", body_style)
    story.append(p_lc_lg)
    story.append(Spacer(1, 3))

    comp_data = [
        [Paragraph("<b>Component</b>", body_bold), Paragraph("<b>LangChain's Role (The Toolkit &amp; Worker)</b>", body_bold), Paragraph("<b>LangGraph's Role (The Conductor &amp; Graph)</b>", body_bold)],
        [Paragraph("<b>Analogy</b>", body_style), Paragraph("The building blocks, tools, and construction workers.", body_style), Paragraph("The architectural blueprint, supervisor, and feedback manager.", body_style)],
        [Paragraph("<b>Execution Flow</b>", body_style), Paragraph("Linear chains (A &rarr; B &rarr; C). No backward loops.", body_style), Paragraph("Cyclic state graphs with branching, looping, and checkpoints.", body_style)],
        [Paragraph("<b>State Memory</b>", body_style), Paragraph("Stateless message passing or simple conversation buffers.", body_style), Paragraph("Centralized, schema-typed blackboard (<code>ResearchState</code>).", body_style)],
        [Paragraph("<b>Key Classes in Our Code</b>", body_style), Paragraph("<code>ChatGroq</code>, <code>HumanMessage</code>, <code>SystemMessage</code>, <code>RecursiveCharacterTextSplitter</code>", code_style), Paragraph("<code>StateGraph</code>, <code>END</code>, conditional edges (<code>_should_continue</code>)", code_style)]
    ]
    t_comp = Table(comp_data, colWidths=[CONTENT_WIDTH * 0.22, CONTENT_WIDTH * 0.39, CONTENT_WIDTH * 0.39])
    t_comp.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#F8FAFC')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 3),
        ('RIGHTPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_comp)
    story.append(Spacer(1, 5))

    story.append(Paragraph("<b>Actual Code Implementation (backend/agents/research_agent.py):</b>", h3_style))
    code_snippet = [
        Paragraph("# 1. Initialize State Machine with Typed Blackboard Memory", code_style),
        Paragraph("workflow = StateGraph(ResearchState)", code_style),
        Paragraph("workflow.add_node('understand_query', self._understand_query)", code_style),
        Paragraph("workflow.add_node('retrieve_evidence', self._retrieve_evidence)", code_style),
        Paragraph("workflow.add_node('critic', self._critic)", code_style),
        Paragraph("workflow.add_node('generate_response', self._generate_response)", code_style),
        Paragraph("# 2. Add Conditional Edge for Self-Correction Cyclic Loop", code_style),
        Paragraph("workflow.add_conditional_edges('critic', self._should_continue, {", code_style),
        Paragraph("    'continue': 'retrieve_evidence',  # Evidence weak? Loop back!", code_style),
        Paragraph("    'end': 'generate_response'        # Verified? Generate final answer", code_style),
        Paragraph("})", code_style),
        Paragraph("# 3. Bounded Iteration Guard Function", code_style),
        Paragraph("def _should_continue(self, state: ResearchState) -> str:", code_style),
        Paragraph("    if state.get('needs_web_search') and state.get('iteration', 0) < 3:", code_style),
        Paragraph("        return 'continue'", code_style),
        Paragraph("    return 'end'", code_style)
    ]
    story.append(make_box(code_snippet, bg_color='#0F172A', border_color='#1E293B', left_accent='#38BDF8', padding=4))
    story.append(Spacer(1, 5))

    story.append(Paragraph("10.5 Master Spoken Interview Responses on LangGraph &amp; Dynamic Queries", sub_title_style))
    
    script_q1 = Paragraph("<b>[INTERVIEW QUESTION]:</b> <i>&ldquo;Why did you choose LangGraph instead of standard LangChain chains for research query processing?&rdquo;</i>", script_q_style)
    script_a1 = Paragraph("<b>CANDIDATE RESPONSE:</b> &ldquo;In scientific discovery, answers cannot be reliably retrieved with a single static prompt chain. If the initial search misses key benchmark tables or failure modes, a linear chain either hallucinates or gives up. We used <b>LangGraph</b> because it models research as a <b>stateful cyclic graph</b>. It dynamically generates 3 to 5 multi-perspective sub-queries, executes hybrid vector and keyword search, and passes extracted claims to an <b>Adversarial Critic node</b>. If evidence is lacking, LangGraph triggers a <b>conditional edge</b> that loops back to retrieve targeted evidence, bounded by a 3-iteration guardrail. LangChain handles our model connectors and text splitters, while LangGraph orchestrates the multi-agent decision loop.&rdquo;", script_a_style)
    
    script_q2 = Paragraph("<b>[INTERVIEW QUESTION]:</b> <i>&ldquo;How do you ensure your LangGraph cycles don't cause infinite loops or high latency?&rdquo;</i>", script_q_style)
    script_a2 = Paragraph("<b>CANDIDATE RESPONSE:</b> &ldquo;Every pass increments an explicit <code>iteration</code> integer inside the typed <code>ResearchState</code>. The conditional edge evaluates <code>iteration &lt; 3</code>. Furthermore, because we deploy Groq LPUs running Qwen 2.5 / LLaMA-3.3 at over 250 tokens per second, even a full 2-cycle self-correcting retrieval loop completes in under 3.4 seconds total latency.&rdquo;", script_a_style)

    story.append(make_box([script_q1, Spacer(1, 2), script_a1, Spacer(1, 3), HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#CBD5E1'), spaceAfter=3), script_q2, Spacer(1, 2), script_a2], bg_color='#F8FAFC', border_color='#CBD5E1', left_accent='#2563EB', padding=4))

    doc.build(story, canvasmaker=DynamicDocCanvas)
    print(f"Appended sections PDF generated successfully: {output_path}")


def merge_with_main_pdf(original_pdf="Markdown Live Preview.pdf", appended_pdf="_appended_sections.pdf", output_pdf="Markdown Live Preview.pdf"):
    with open(original_pdf, "rb") as f_in:
        orig_bytes = f_in.read()
    reader_orig = pypdf.PdfReader(io.BytesIO(orig_bytes))
    orig_pages = len(reader_orig.pages)
    
    reader_app = pypdf.PdfReader(appended_pdf)
    app_pages = len(reader_app.pages)
    
    print(f"Original pages: {orig_pages}, Appended pages: {app_pages}")
    
    writer = pypdf.PdfWriter()
    
    # We take the first 14 pages (Sections 1 through 8)
    target_orig_pages = 14 if orig_pages >= 14 else orig_pages
    for i in range(target_orig_pages):
        writer.add_page(reader_orig.pages[i])
        
    for i in range(app_pages):
        writer.add_page(reader_app.pages[i])
        
    temp_output = "_merged_master_temp.pdf"
    with open(temp_output, "wb") as f_out:
        writer.write(f_out)
        
    # Replace original
    os.replace(temp_output, original_pdf)
    print(f"Successfully updated '{output_pdf}'. New total pages: {len(writer.pages)}")
    
    # Clean up temp appended file
    if os.path.exists(appended_pdf):
        os.remove(appended_pdf)

if __name__ == '__main__':
    build_appended_sections_pdf()
    merge_with_main_pdf()
