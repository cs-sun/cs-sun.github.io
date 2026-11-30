# Changsheng Sun — Curriculum Vitae

Ph.D. Candidate, School of Computing, National University of Singapore

- Email: cssun@u.nus.edu
- Mobile / WhatsApp / WeChat: +65 8039 5393
- Homepage: https://sunchangsheng.com
- LinkedIn: https://www.linkedin.com/in/changshengsun/
- Google Scholar: https://scholar.google.com/citations?user=1M5_gpIAAAAJ (700+ citations, h-index 7)
- Location: Singapore
- Last updated: 2026-11-30

## Profile

Ph.D. candidate in Computer Science at the NUS PLSE Lab, working at the intersection of Trustworthy Machine Learning, AI & Agent Security, and Software Engineering. Focused on trustworthiness assurance through risk-aware optimization and software engineering methods, spanning geometric learning models to reliable and capable AI systems, with particular focus on coding agents, long-horizon AI agents, agent security, and verifiable agent evaluation & self-improvement. Hands-on research and engineering experience across LLMs, coding agents, reinforcement learning, GNNs, CNNs, 3D vision, and large-scale data systems. Recently led SWE-Continuum, a verifiable multi-stage framework and DAG task compiler to study behavioral continuity, reliability, robustness, and self-improvement in long-horizon agent systems.

## Technical Skills

- **Agent Systems & AI Security:** Coding agents, long-horizon AI agents, agent security, LLM safety & jailbreak analysis, agent benchmarking & verifiable evaluation, trajectory analysis, error recovery, verifiable self-improvement, task decomposition, tool-use workflows.
- **ML Core & Modeling:** Trustworthy ML, adversarial robustness, risk-aware optimization (CVaR), explainable AI (XAI), runtime failure detection, deep reinforcement learning (DQN), graph neural networks (GNNs), CNNs, 3D point-cloud & urban 3D modeling.
- **Systems, Data & Frameworks:** Python, SQL, Bash; PyTorch, TensorFlow, PyTorch Geometric (PyG), DGL, scikit-learn; rollout/evaluation & automated data curation pipelines, Docker, Harbor, Ray (distributed RL), Apache Spark, ClickHouse (TB-scale data), Linux, Git.
- **Languages:** English (Fluent), Mandarin Chinese (Native).

## Education

### Doctor of Philosophy in Computer Science — National University of Singapore, Singapore
Jan. 2022 – Dec. 2026

- Advisor: Prof. Jin Song Dong (PLSE Lab)
- Thesis: *Trustworthy Geometric Learning: From Structural Biases to Risk-Aware Robustness* (Thesis Submitted)

### Master of Computing in Artificial Intelligence — National University of Singapore, Singapore
Aug. 2020 – Dec. 2021

- Spatiotemporal forecasting on TB-scale parking and telecom data (with Prof. Roger Zimmermann).

### Bachelor of Engineering in Computer Science — Xidian University, Xi'an, China
Sep. 2015 – Jul. 2019

- Outstanding Undergraduate Thesis (ranked 1st of 550): *Sublinear-Time Influence Maximization via Submodular Adaptivity* (Advisor: Prof. Hui Li).

## Experience

### SoTA AI Lab (sotalab.ai), Zhihu Inc. — Singapore
Research Intern; Project Lead & First Author, SWE-Continuum | Jun. 2026 – Oct. 2026

- Led a 10-person cross-institution team (including collaborators from Moonshot AI / Kimi and CityU HK) to study behavioral continuity, reliability, robustness, and self-improvement in long-horizon coding agent systems (from problem formulation to ICLR submission in 4 months).
- Architected an automated GitHub-to-task data curation pipeline, agent benchmarking harness, and verifiable DAG task compiler converting real-world repositories into dependency-aware, multi-stage coding workflows with executable stage verifiers.
- Designed fine-grained trajectory analysis metrics beyond binary pass/fail, measuring capability acquisition, behavior preservation, regression/error recovery, and token/latency/cost efficiency, to diagnose agent robustness and guide verifiable self-improvement.

### School of Computing, National University of Singapore — Singapore
Ph.D. Researcher, Machine Learning & Trustworthy AI | Jan. 2022 – Present

- **Risk-Aware Graph Explanation:** Designed a training-free CVaR safety filter for GNN explanations using Hutchinson estimation, reducing complexity from O(|E|^2) to O(|E|) and improving explanation stability by 60–80% on OGBN-Products (2.4M nodes, 61M edges) without fidelity loss.
- **Direction-Aware GNNs & Explainability:** Proposed DiGEX for directed graph explanation (up to +15% AUC on direction-sensitive benchmarks, IEEE S&P Workshops 2025); co-developed DiGCN (NeurIPS 2020), integrated into PyTorch Geometric (PyG).
- **3D Vision Robustness:** Co-developed PointCVaR, a training-free, model-agnostic CVaR outlier filter for robust 3D point-cloud classification (AAAI 2024 Oral); co-authored Campus3D V2, a city-scale urban 3D benchmark (under review at CVPR).
- **LLM & Agent Safety:** Corresponding author of a comprehensive survey on modern LLM jailbreak attack surfaces, threat models, and defenses (ACL Findings 2026).

Research Assistant (Supervisors: Prof. Jin Song Dong, Prof. Yan Xiao) | Jul. 2021 – Dec. 2021

- **Runtime Input Repair (CNNs):** Built InputReflector to detect and repair distribution-shifted image inputs without retraining, boosting accuracy by +30.78% across three vision datasets (ASE 2022).
- **Large-Scale Data Pipelines:** Built end-to-end Spark / ClickHouse pipelines over TB-scale Singapore parking and telecom data for directed-graph spatiotemporal forecasting (Directed Graph WaveNet).

### Singtel–NUS Cyber Security R&D Lab — Singapore
Research Intern (Supervisors: Prof. David S. Rosenblum, Prof. Ivan Beschastnikh) | Jan. 2020 – Jun. 2020

- **Runtime Failure Monitoring (CNNs):** Built SelfChecker, a deployment-time white-box CNN failure monitor using intermediate-layer signals and density estimation; caught 60.56% of wrong predictions at a 2.04% false-alarm rate and 34.98 ms average overhead, including autonomous-driving models (ICSE 2021).

### JD Intelligent Cities Research, JD.com, Inc. (MSRA Urban Computing Group) — Beijing, China
Research Intern & Algorithm Engineer (Supervisor: Prof. Yu Zheng) | Jan. 2018 – Jun. 2018

- **Intelligent City Research Prototype (Distributed RL):** Prototyped a Ray-based distributed DQN training pipeline for large-scale spatiotemporal data, focusing on training scalability, experiment automation, and bottleneck profiling.

## Publications

Notation: † = first / co-first author; * = corresponding author. C = conference, J = journal, P = preprint / under review.

- [P6] Campus3D V2: A City-Scale Aerial Benchmark for Urban 3D Reconstruction Methods and Applications. Xinke Li, Yufei Xi, Guanbo Zhao, Chongshou Li, Changsheng Sun*. *Under review at CVPR*, 2027.
- [P5] SWE-Continuum: Multi-Stage Profiling of Behavioral Continuity in Long-Horizon Agents. Changsheng Sun†, Ruihan Yang, Yijun Zeng, Hao Cui, Haochun Liao, Hanna Seah, Linxi Yu, Xiaosong Gao, Xinke Li. *Under review at ICLR*, 2027.
- [C6] From Attack Surfaces to Actual Operations: A Survey of Modern LLM Jailbreaks. Ruikang Zhou, Changsheng Sun*, Mark Huasong Meng. *ACL Findings*, 2026.
- [P4] Risk-Aware Robust Graph Network Explanation. Changsheng Sun†, Xinke Li, Jin Song Dong. *Under review*, 2026.
- [C5] Ignoring Directionality Leads to Compromised Graph Neural Network Explanations. Changsheng Sun†, Xinke Li, Jin Song Dong. *IEEE S&P Workshops*, 2025.
- [C4] PointCVaR: Risk-optimized Outlier Removal for Robust 3D Point Cloud Classification. Xinke Li, Junchi Lu, Henghui Ding, Changsheng Sun, Joey Tianyi Zhou, Chee Yeow Meng. *AAAI (Oral)*, 2024.
- [C3] Repairing Failure-inducing Inputs with Input Reflection. Yan Xiao, Yun Lin, Ivan Beschastnikh, Changsheng Sun, David S. Rosenblum, Jin Song Dong. *ASE*, 2022.
- [J1] PIANO: Influence Maximization Meets Deep Reinforcement Learning. Hui Li, Mengting Xu, Sourav S. Bhowmick, Shafiq Joty Rayhan, Changsheng Sun, Jiangtao Cui. *IEEE TCSS*, 2022.
- [C2] Self-Checking Deep Neural Networks in Deployment. Yan Xiao, Ivan Beschastnikh, David S. Rosenblum, Changsheng Sun, Sebastian Elbaum, Yun Lin, Jin Song Dong. *ICSE*, 2021.
- [P3] Generalizing Neural Networks by Reflecting Deviating Data in Production. Yan Xiao, Yun Lin, Ivan Beschastnikh, Changsheng Sun, David S. Rosenblum, Jin Song Dong. *arXiv preprint*, 2021.
- [C1] Digraph Inception Convolutional Networks. Zekun Tong, Yuxuan Liang, Changsheng Sun, Xinke Li, David S. Rosenblum, Andrew Lim. *NeurIPS*, 2020.
- [P2] Directed Graph Convolutional Network. Zekun Tong, Yuxuan Liang, Changsheng Sun, David S. Rosenblum, Andrew Lim. *arXiv preprint*, 2020.
- [P1] Disco: Influence Maximization Meets Network Embedding and Deep Learning. Hui Li, Mengting Xu, Sourav S. Bhowmick, Changsheng Sun, Zhongyuan Jiang, Jiangtao Cui. *arXiv preprint*, 2019.

## Selected Talks

- *Toward Dependable Long-Horizon Coding Agents: Multi-Stage Profiling of Behavioral Continuity*. PRDC 2026 / Trusted AI Summit 2026, Hong Kong SAR, Dec. 2026 (Upcoming).
- *Beyond Final Scores: Verifiable Multi-Stage Evaluation of Long-Horizon Coding Agents with SWE-Continuum*. SoTALab Research Blog, Nov. 2026.
- *What The Password Game Reveals About the Future of Long-Horizon Agents (CUA)*. Zhihu AI Club, Sep. 2026.
- *PointCVaR: Risk-optimized Outlier Removal for Robust 3D Point Cloud Classification*. AAAI 2024 Oral Presentation, Vancouver, Canada, Jan. 2024.

## Teaching & Mentoring

- **Teaching Assistant, NUS (AY2022/23 – AY2023/24):** CS5232 Formal Specification & Design Techniques; CS4218 Software Testing; CS4211 Formal Methods for Software Engineering.
- **Research Mentoring:** SWE-Continuum Research Team (sotalab.ai, 2026); Ruikang Zhou (TUM M.Sc., ACL Findings 2026); Tianle Ren (NUS FYP, 2023–2024); Brian Shi (MIT Summer Intern, 2023).

## Academic Service & Awards

- **Reviewer / PC:** NeurIPS, ICML, ICLR, AAAI, WWW, FSE, ASE, ISACE (2022–2027).
- **Awards & Funding:** NUS Research Scholarship (2022–2026); SoC Tuition Fee Support Award; Student Travel Grants (IEEE S&P 2025, AAAI 2024, ASE 2022); Outstanding Undergraduate Thesis, ranked 1st of 550 (Xidian University, 2019); Honorable Mention, MCM/ICM (2017, 2018).
