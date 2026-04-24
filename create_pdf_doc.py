"""
create_pdf_doc.py — Script to generate a PDF document for the knowledge base.

Run this once to create the required PDF document:
  python create_pdf_doc.py

Requires: pip install reportlab
"""

import os
import sys
from pathlib import Path


def create_pdf():
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib.colors import HexColor, black, white
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, PageBreak,
            HRFlowable, Table, TableStyle
        )
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    except ImportError:
        print("Installing reportlab...")
        os.system(f"{sys.executable} -m pip install reportlab -q")
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib.colors import HexColor, black, white
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, PageBreak,
            HRFlowable, Table, TableStyle
        )
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

    output_path = Path("data") / "06_quantum_computing.pdf"
    output_path.parent.mkdir(exist_ok=True)

    # ─── Document setup ──────────────────────────────────────────
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=2.5 * cm,
        leftMargin=2.5 * cm,
        topMargin=2.5 * cm,
        bottomMargin=2.5 * cm,
        title="Quantum Computing: Principles, Algorithms, and Future Applications",
        author="RAG Knowledge Base",
    )

    # ─── Styles ──────────────────────────────────────────────────
    PURPLE = HexColor("#5B4FCF")
    LIGHT_GRAY = HexColor("#F5F5F5")

    base_styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=base_styles["Title"],
        fontSize=24,
        textColor=PURPLE,
        spaceAfter=12,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=base_styles["Normal"],
        fontSize=12,
        textColor=HexColor("#666666"),
        spaceAfter=20,
        alignment=TA_CENTER,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=base_styles["Heading1"],
        fontSize=16,
        textColor=PURPLE,
        spaceBefore=18,
        spaceAfter=8,
        fontName="Helvetica-Bold",
        borderPad=4,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=base_styles["Heading2"],
        fontSize=13,
        textColor=HexColor("#333333"),
        spaceBefore=12,
        spaceAfter=6,
        fontName="Helvetica-Bold",
    )
    body_style = ParagraphStyle(
        "Body",
        parent=base_styles["Normal"],
        fontSize=10.5,
        leading=16,
        spaceAfter=10,
        alignment=TA_JUSTIFY,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=20,
        bulletIndent=5,
        spaceAfter=4,
    )

    story = []

    # ─── Cover ──────────────────────────────────────────────────
    story.append(Spacer(1, 2 * cm))
    story.append(Paragraph(
        "Quantum Computing",
        title_style
    ))
    story.append(Paragraph(
        "Principles, Algorithms, and Future Applications",
        subtitle_style
    ))
    story.append(HRFlowable(width="100%", thickness=2, color=PURPLE))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(
        "A comprehensive technical overview for the RAG Knowledge Base",
        subtitle_style
    ))
    story.append(Spacer(1, 1 * cm))

    # ─── Content ─────────────────────────────────────────────────
    sections = [
        (
            "Introduction to Quantum Computing",
            """Quantum computing is a fundamentally different paradigm of computation that harnesses the 
principles of quantum mechanics — superposition, entanglement, and interference — to process 
information in ways impossible for classical computers. While a classical computer stores and 
processes information as bits (each either 0 or 1), a quantum computer uses quantum bits, or 
qubits, which can exist in multiple states simultaneously, enabling certain computations to be 
performed exponentially faster.

The theoretical foundation was laid by physicist Richard Feynman, who proposed in 1982 that 
quantum systems could only be efficiently simulated by quantum computers. Peter Shor's 1994 
algorithm for factoring large integers in polynomial time — a problem believed to be intractable 
for classical computers — and Lov Grover's 1996 search algorithm demonstrated the immense 
potential of quantum computation. Today, companies including IBM, Google, IonQ, Rigetti, and 
startups backed by major investors are racing to build practical, fault-tolerant quantum computers."""
        ),
        (
            "Quantum Mechanics Foundations",
            """Three quantum mechanical phenomena underpin quantum computing:

Superposition: A qubit is not simply 0 or 1 — it can exist in a superposition of both states 
simultaneously. Mathematically, a qubit's state is described by the vector |ψ⟩ = α|0⟩ + β|1⟩, 
where α and β are complex probability amplitudes and |α|² + |β|² = 1. Upon measurement, the 
qubit collapses to either 0 (with probability |α|²) or 1 (with probability |β|²). This allows 
an n-qubit system to represent 2ⁿ states simultaneously.

Entanglement: Two or more qubits can be entangled such that the quantum state of each cannot 
be described independently. Measuring one instantly determines the correlated state of the other, 
regardless of physical distance — what Einstein called "spooky action at a distance." Entanglement 
is a critical resource for quantum communication (quantum key distribution) and quantum algorithms.

Quantum Interference: Quantum algorithms are designed to constructively interfere probability 
amplitudes corresponding to correct answers and destructively interfere amplitudes corresponding 
to wrong answers, making correct answers more probable upon measurement. This is the core 
mechanism by which algorithms like Grover's search achieve speedup."""
        ),
        (
            "Quantum Hardware: Building Qubits",
            """Building stable, controllable qubits is the central engineering challenge. Multiple physical 
implementations are being pursued:

Superconducting Qubits: Currently the most advanced approach, used by IBM and Google. These are 
tiny circuits fabricated using superconducting materials (aluminium, niobium) cooled to near 
absolute zero (~15 millikelvin — colder than outer space) using dilution refrigerators. Google's 
Sycamore processor (53 qubits) claimed quantum supremacy in 2019 by performing a sampling task 
in 200 seconds that would take classical supercomputers thousands of years. IBM's Heron processor 
(2023) reaches 133 qubits.

Trapped Ions: Ions (charged atoms) are suspended using electromagnetic fields and their quantum 
states (energy levels) serve as qubits. IonQ and Honeywell (Quantinuum) use this approach. Trapped 
ion qubits have very high fidelity and long coherence times but are currently harder to scale.

Photonic Qubits: Use individual photons as qubits. PsiQuantum aims to build silicon photonics-based 
quantum computers manufacturable using standard semiconductor fabs.

Topological Qubits: Microsoft is pursuing a fundamentally different approach using exotic quasi-particles 
called non-Abelian anyons, which are theoretically highly resistant to decoherence.

Decoherence and Error Rates: The major challenge for all qubit types is decoherence — the loss of 
quantum information due to interaction with the environment. Current qubits have error rates of 
0.1–1% per gate operation, compared to the 10⁻¹⁵ error rate of classical transistors. Fault-tolerant 
quantum computing requires quantum error correction (QEC), which uses many physical qubits to 
encode one logical qubit."""
        ),
        (
            "Key Quantum Algorithms",
            """Several landmark quantum algorithms demonstrate the potential advantages of quantum computation:

Shor's Algorithm (1994): Factors large integers in polynomial time O(log³N) versus the best 
known classical algorithm's sub-exponential time. The ability to efficiently factor numbers would 
break RSA encryption (which relies on the computational hardness of factoring large semiprimes), 
making quantum-safe cryptography an urgent priority.

Grover's Algorithm (1996): Provides a quadratic speedup for unstructured search problems. Searching 
an unsorted database of N items requires O(N) classical operations but only O(√N) quantum operations. 
While not the exponential speedup of Shor's algorithm, Grover's algorithm has broad applicability 
across database search, optimisation, and machine learning.

Quantum Fourier Transform (QFT): A quantum analogue of the discrete Fourier transform, computable 
exponentially faster than the classical Fast Fourier Transform (FFT). The QFT is a subroutine in 
many quantum algorithms including Shor's.

Variational Quantum Eigensolver (VQE): A hybrid classical-quantum algorithm for finding the lowest 
energy eigenvalue of a quantum system — directly applicable to quantum chemistry and materials 
science. VQE is executable on current noisy intermediate-scale quantum (NISQ) devices.

Quantum Approximate Optimisation Algorithm (QAOA): A hybrid algorithm for combinatorial 
optimisation problems (logistics, scheduling, financial portfolio optimisation) on NISQ hardware."""
        ),
        (
            "Quantum Advantage and NISQ Era",
            """The term Quantum Advantage (or quantum supremacy) refers to a quantum computer solving a 
problem faster than any classical computer. Google's 2019 Sycamore demonstration was the first 
claim of this milestone, though IBM subsequently argued classical algorithms were more efficient 
than Google claimed at the specific sampling task.

We are currently in the Noisy Intermediate-Scale Quantum (NISQ) era — devices with 50–1000 qubits 
that are too error-prone for fault-tolerant applications but can explore potential near-term 
quantum advantage on specific problems. The NISQ era is important for developing quantum algorithms 
and error mitigation techniques, but most transformative applications await fault-tolerant systems.

Fault-Tolerant Quantum Computing (FTQC) — the ultimate goal — requires quantum error correction 
encoding thousands of physical qubits per logical qubit. IBM's roadmap targets practical FTQC 
systems with 100,000+ physical qubits by 2033. Google aims for its own quantum computing milestones 
on a similar timeline."""
        ),
        (
            "Applications and Impact",
            """When large-scale fault-tolerant quantum computers become available, they could transform 
multiple industries:

Drug Discovery and Materials Science: Quantum computers can simulate molecular quantum chemistry 
exactly — enabling design of new drugs, catalysts, and materials from first principles. Simulating 
the FeMo-co cofactor of nitrogenase (an enzyme that fixes atmospheric nitrogen) could unlock 
room-temperature nitrogen fixation, revolutionising fertiliser production and reducing agricultural 
energy consumption.

Cryptography: Shor's algorithm threatens RSA and ECC encryption. The security community is 
transitioning to post-quantum cryptography (PQC) algorithms — NIST standardised four PQC 
algorithms in 2024, based on lattice cryptography, hash functions, and code-based cryptography.

Quantum Machine Learning: Quantum algorithms may offer advantages for specific ML tasks — 
sampling from complex probability distributions, solving linear systems (HHL algorithm), and 
quantum neural networks. However, significant open questions remain about practical advantage 
versus classical ML.

Optimisation: Logistics (routing, scheduling), financial portfolio optimisation, and supply 
chain problems often involve NP-hard combinatorial optimisation. Quantum approaches may provide 
practical speedups for industrially relevant problem sizes.

Quantum Communication and Networks: Quantum key distribution (QKD) uses quantum entanglement 
to distribute cryptographic keys with information-theoretic security. China's Micius satellite 
demonstrated satellite-based QKD in 2017. Quantum repeaters could eventually enable a 
"quantum internet" with fundamentally more secure communication."""
        ),
        (
            "The Quantum Computing Landscape",
            """The quantum computing industry has attracted over $35 billion in cumulative investment as 
of 2024. Key players span hardware, software, and cloud access:

Hardware Leaders: IBM (superconducting, Quantum Network cloud access), Google (superconducting, 
Sycamore/Willow), IonQ (trapped ion, publicly traded), Quantinuum (trapped ion, H-series), 
Rigetti (superconducting), PsiQuantum (photonic, deep-pocketed stealth mode).

Quantum Cloud Platforms: IBM Quantum Network, Amazon Braket, Microsoft Azure Quantum, and 
Google Cloud Quantum Computing Service provide cloud access to quantum hardware and simulators for 
research and development.

National Programmes: The US National Quantum Initiative (2018, $1.2B+), the EU Quantum Flagship 
(€1B), China's massive investment programme, the UK's £2.5B National Quantum Strategy, and India's 
National Quantum Mission ($730M) reflect the strategic importance governments place on quantum 
computing leadership.

Timeline Expectations: Most experts believe practically useful fault-tolerant quantum computers 
are 10–15 years away. Near-term NISQ applications may demonstrate advantage on narrowly defined 
problems in chemistry and optimisation sooner. The field is advancing rapidly, with qubit counts, 
fidelities, and circuit depths improving each year."""
        ),
        (
            "Conclusion",
            """Quantum computing represents one of the most profound technological frontiers of the 21st century. 
By exploiting superposition, entanglement, and interference, quantum computers can in principle solve 
classes of problems — molecular simulation, factoring, combinatorial optimisation — that are 
intractable for classical machines. The theoretical landscape is rich, with landmark algorithms 
established for cryptography-breaking, chemistry simulation, and database search.

The engineering challenges are immense: maintaining quantum coherence, achieving low error rates, 
scaling to millions of qubits, and operating at millikelvin temperatures. The NISQ era, while limited, 
is generating important insights and building the engineering ecosystem for the fault-tolerant systems 
to come. Industries from pharmaceuticals to finance to cybersecurity are actively preparing for the 
quantum era — both to exploit its capabilities and to defend against its threats to current encryption.

The trajectory is clear: quantum computing will reshape computation, materials, drug discovery, 
and information security in the decades ahead. Understanding its principles, honest about its 
current limitations, and strategic in its preparation, is essential for any organisation navigating 
the technology landscape of the 2030s and beyond."""
        ),
    ]

    for title, content in sections:
        story.append(Paragraph(title, h1_style))
        story.append(HRFlowable(width="100%", thickness=0.5, color=HexColor("#CCCCCC")))
        story.append(Spacer(1, 0.3 * cm))
        for para in content.split("\n\n"):
            para = para.strip()
            if para:
                story.append(Paragraph(para, body_style))
        story.append(Spacer(1, 0.5 * cm))

    # ─── Build ───────────────────────────────────────────────────
    doc.build(story)
    print(f"[✔] PDF created: {output_path}")
    print(f"    Size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    create_pdf()
