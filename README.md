# Multidimensional Gender Inequality Research System

A comprehensive agentic research framework for analyzing gender disparity across decision-making hierarchies in India.

## Overview

This project develops a novel methodology for measuring gender inequality that goes beyond simple representation metrics. We introduce the **Decision Power Index (DPI)** framework, which quantifies not just who holds positions, but how much effective decision-making power they actually wield.

### Key Innovation

Traditional indices (WEF Global Gender Gap, UNDP GII) measure representation. Our framework measures **power transmission** - what fraction of a decision-maker's intent reaches the final outcome unchanged.

```
DPI = Position Weight × Decision Transmission Ratio
```

### Research Domains

1. **Corporate**: Board → C-Suite → Directors → Managers → Staff
2. **Political**: Union → State → District → Block → Panchayat → Household
3. **Educational**: Ministry → UGC/AICTE → University → College → Department
4. **Household**: Financial → Healthcare → Children → Daily decisions

## Agentic Research Team

This system employs 12 specialized AI research agents coordinated by an orchestrator:

| Category | Agents |
|----------|--------|
| **Methodology & Theory** | Methodologist, Philosopher, Critical Reviewer |
| **Domain Specialists** | Gender Researcher, Political Scientist, Econometrician |
| **Data & Analysis** | Data Collector, Data Scientist, Survey Designer |
| **Field & Output** | Field Coordinator, Report Writer, Presentation Specialist |

## Human Field Agent

Human fieldworkers operate using standardized protocols and training materials in `human_field_agent/`, enabling consistent primary data collection across all domains.

## Metrics

| Metric | Description |
|--------|-------------|
| **Decision Power Index (DPI)** | Effective power wielded by a position holder |
| **Skills-Competency Index (SCI)** | Weighted sum of demonstrated competencies |
| **Effective Agency Score (EAS)** | Geometric mean of power and competency |
| **Agency-Power Gap (APG)** | Where skills exist but power doesn't |

## Data Sources

- NFHS-5 (National Family Health Survey)
- NSS 80th Round (Telecom/ICT Skills)
- Time Use Survey 2024
- Periodic Labour Force Survey
- Election Commission of India
- SEBI LODR Filings
- AISHE (Higher Education Statistics)

## Project Structure

```
gender-inequality-research/
├── agents/              # AI research agents
├── core/                # DPI, SCI calculations
├── domains/             # Domain-specific analysis
├── data/                # Data ingestion and processing
├── surveys/             # Survey instruments
├── outputs/             # Reports and visualizations
├── human_field_agent/   # Human fieldworker materials
└── tests/               # Test suite
```

## Setup

```bash
pip install -r requirements.txt
```

## License

See LICENSE file.
