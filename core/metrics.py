"""
Composite Metrics Module

This module combines DPI and SCI into higher-order metrics that capture
the multidimensional nature of gender inequality in decision-making.

Key metrics:
- Effective Agency Score (EAS): √(DPI × SCI) - geometric mean of power and skill
- Agency-Power Gap (APG): SCI - DPI - identifies mismatches between capability and power
- Cross-Domain Transferability (CDT): correlation of power across domains
- Organizational Gender Equity Score (OGES): aggregate organizational metric
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from .decision_power import DecisionPowerIndex, Gender
from .skills_competency import SkillsCompetencyIndex


class EffectiveAgencyScore(BaseModel):
    """
    Effective Agency Score (EAS) combines power and competency into
    a single measure of effective agency.
    
    EAS = √(DPI × SCI)
    
    The geometric mean is used because:
    1. Both factors are necessary for effective agency
    2. Low scores in either dimension pull down the overall score
    3. It's more sensitive to imbalances than arithmetic mean
    
    Interpretation:
    - EAS ≈ 0.8+: High agency (both power and skill)
    - EAS ≈ 0.5-0.8: Moderate agency (may have imbalance)
    - EAS < 0.5: Limited agency (constrained by power and/or skill)
    """
    individual_id: str
    dpi: float = Field(ge=0, le=1)
    sci: float = Field(ge=0, le=1)
    
    def calculate(self) -> float:
        """Calculate Effective Agency Score."""
        return np.sqrt(self.dpi * self.sci)
    
    @property
    def eas(self) -> float:
        """Convenience property for EAS value."""
        return self.calculate()
    
    def agency_profile(self) -> str:
        """Return human-readable agency profile."""
        eas = self.eas
        if eas >= 0.8:
            return "High Agency"
        elif eas >= 0.6:
            return "Moderate-High Agency"
        elif eas >= 0.4:
            return "Moderate Agency"
        elif eas >= 0.2:
            return "Limited Agency"
        else:
            return "Very Limited Agency"


class AgencyPowerGap(BaseModel):
    """
    Agency-Power Gap (APG) identifies mismatches between capability and power.
    
    APG = SCI - DPI
    
    Interpretation:
    - APG > 0: Skills exceed power (underutilized potential, constrained agency)
    - APG ≈ 0: Skills match power (balanced)
    - APG < 0: Power exceeds skills (may indicate tokenism or inheritance)
    
    This is particularly important for identifying:
    1. Women with skills but no decision authority
    2. Women in powerful positions lacking relevant skills
    3. Systemic patterns across organizations/sectors
    """
    individual_id: str
    sci: float = Field(ge=0, le=1)
    dpi: float = Field(ge=0, le=1)
    
    def calculate(self) -> float:
        """Calculate Agency-Power Gap."""
        return self.sci - self.dpi
    
    @property
    def apg(self) -> float:
        """Convenience property for APG value."""
        return self.calculate()
    
    def gap_type(self) -> str:
        """Return gap classification."""
        apg = self.apg
        if apg > 0.2:
            return "Significantly Underutilized"
        elif apg > 0.05:
            return "Moderately Underutilized"
        elif apg >= -0.05:
            return "Balanced"
        elif apg >= -0.2:
            return "Skill Development Needed"
        else:
            return "Potential Tokenism"
    
    def policy_implication(self) -> str:
        """Return policy implication based on gap type."""
        gap_type = self.gap_type()
        implications = {
            "Significantly Underutilized": "Remove barriers to decision-making authority",
            "Moderately Underutilized": "Create pathways for skill-matched advancement",
            "Balanced": "Maintain current trajectory",
            "Skill Development Needed": "Provide capacity building and mentorship",
            "Potential Tokenism": "Assess if position is substantive or symbolic",
        }
        return implications.get(gap_type, "Further assessment needed")


class OrganizationalGenderEquityScore(BaseModel):
    """
    Organizational Gender Equity Score (OGES) measures aggregate
    gender equity in decision power across an organization.
    
    OGES = Σ(Female DPI) / Σ(All DPI)
    
    Extended version incorporates:
    - Level-weighted equity (higher levels weighted more)
    - Skill-adjusted equity (accounting for EAS not just DPI)
    - Trend indicators (improving/declining)
    """
    organization_id: str
    organization_name: str
    individual_scores: List[Tuple[str, Gender, float, float]] = Field(
        default_factory=list
    )  # (individual_id, gender, dpi, sci)
    
    def calculate_basic_oges(self) -> float:
        """Calculate basic OGES based on DPI only."""
        if not self.individual_scores:
            return 0.0
        
        female_dpi_sum = sum(
            dpi for _, gender, dpi, _ in self.individual_scores
            if gender == Gender.FEMALE
        )
        total_dpi_sum = sum(dpi for _, _, dpi, _ in self.individual_scores)
        
        return female_dpi_sum / total_dpi_sum if total_dpi_sum > 0 else 0.0
    
    def calculate_eas_adjusted_oges(self) -> float:
        """Calculate OGES based on EAS instead of raw DPI."""
        if not self.individual_scores:
            return 0.0
        
        female_eas_sum = sum(
            np.sqrt(dpi * sci) for _, gender, dpi, sci in self.individual_scores
            if gender == Gender.FEMALE
        )
        total_eas_sum = sum(
            np.sqrt(dpi * sci) for _, _, dpi, sci in self.individual_scores
        )
        
        return female_eas_sum / total_eas_sum if total_eas_sum > 0 else 0.0
    
    def gender_breakdown(self) -> Dict[str, Dict[str, float]]:
        """Return detailed breakdown by gender."""
        result = {}
        for gender in Gender:
            gender_scores = [
                (dpi, sci) for _, g, dpi, sci in self.individual_scores
                if g == gender
            ]
            if gender_scores:
                dpis = [dpi for dpi, _ in gender_scores]
                scis = [sci for _, sci in gender_scores]
                eass = [np.sqrt(dpi * sci) for dpi, sci in gender_scores]
                apgs = [sci - dpi for dpi, sci in gender_scores]
                
                result[gender.value] = {
                    "count": len(gender_scores),
                    "mean_dpi": np.mean(dpis),
                    "mean_sci": np.mean(scis),
                    "mean_eas": np.mean(eass),
                    "mean_apg": np.mean(apgs),
                    "total_dpi": sum(dpis),
                }
        
        return result
    
    @property
    def oges(self) -> float:
        """Convenience property for basic OGES."""
        return self.calculate_basic_oges()


class CrossDomainTransferability(BaseModel):
    """
    Cross-Domain Transferability (CDT) measures how power in one domain
    affects power in other domains for the same individual.
    
    CDT(i,j) = correlation(DPI_domain_i, DPI_domain_j)
    
    This captures spillover effects and helps identify:
    1. Whether power is domain-specific or generalizable
    2. If household power translates to public domain power
    3. Structural vs. individual barriers to power
    """
    individual_id: str
    domain_dpis: Dict[str, float] = Field(default_factory=dict)  # domain -> DPI
    domain_scis: Dict[str, float] = Field(default_factory=dict)  # domain -> SCI
    
    def get_domains(self) -> List[str]:
        """Get list of domains with data."""
        return list(self.domain_dpis.keys())
    
    def calculate_domain_correlation(
        self,
        domain1: str,
        domain2: str
    ) -> Optional[float]:
        """Calculate DPI correlation between two domains (needs population data)."""
        # Note: This requires population-level data to calculate correlation
        # For individual level, we compare raw values
        if domain1 not in self.domain_dpis or domain2 not in self.domain_dpis:
            return None
        
        # For individual comparison, return ratio-based similarity
        dpi1 = self.domain_dpis[domain1]
        dpi2 = self.domain_dpis[domain2]
        
        if dpi1 == 0 and dpi2 == 0:
            return 1.0  # Both zero = similar
        if dpi1 == 0 or dpi2 == 0:
            return 0.0  # One zero = not similar
        
        # Ratio-based similarity (1 if equal, decreases with difference)
        ratio = min(dpi1, dpi2) / max(dpi1, dpi2)
        return ratio
    
    def power_concentration_index(self) -> float:
        """
        Calculate how concentrated power is across domains.
        
        High concentration = power in few domains
        Low concentration = evenly distributed power
        """
        if not self.domain_dpis:
            return 0.0
        
        dpis = list(self.domain_dpis.values())
        total = sum(dpis)
        
        if total == 0:
            return 0.0
        
        # Herfindahl-Hirschman style index
        shares = [dpi / total for dpi in dpis]
        hhi = sum(s ** 2 for s in shares)
        
        # Normalize: 1/n (equal distribution) to 1 (all in one domain)
        n = len(dpis)
        normalized = (hhi - 1/n) / (1 - 1/n) if n > 1 else 1.0
        
        return normalized


def calculate_all_metrics(
    dpi: float,
    sci: float,
    gender: Gender = Gender.FEMALE
) -> Dict[str, Any]:
    """
    Calculate all composite metrics for an individual.
    
    Args:
        dpi: Decision Power Index (0-1)
        sci: Skills-Competency Index (0-1)
        gender: Gender of individual
    
    Returns:
        Dictionary with all metric values and interpretations
    """
    eas_obj = EffectiveAgencyScore(individual_id="temp", dpi=dpi, sci=sci)
    apg_obj = AgencyPowerGap(individual_id="temp", dpi=dpi, sci=sci)
    
    return {
        "dpi": dpi,
        "sci": sci,
        "eas": eas_obj.eas,
        "eas_profile": eas_obj.agency_profile(),
        "apg": apg_obj.apg,
        "apg_type": apg_obj.gap_type(),
        "apg_policy_implication": apg_obj.policy_implication(),
        "gender": gender.value,
    }


def calculate_population_metrics(
    individuals: List[Tuple[str, Gender, float, float]]  # id, gender, dpi, sci
) -> Dict[str, Any]:
    """
    Calculate aggregate metrics for a population.
    
    Args:
        individuals: List of (id, gender, dpi, sci) tuples
    
    Returns:
        Dictionary with population-level metrics
    """
    if not individuals:
        return {"error": "No individuals provided"}
    
    oges = OrganizationalGenderEquityScore(
        organization_id="population",
        organization_name="Population",
        individual_scores=individuals,
    )
    
    # Calculate distributions
    dpis = [dpi for _, _, dpi, _ in individuals]
    scis = [sci for _, _, _, sci in individuals]
    eass = [np.sqrt(dpi * sci) for _, _, dpi, sci in individuals]
    apgs = [sci - dpi for _, _, dpi, sci in individuals]
    
    female_dpis = [dpi for _, g, dpi, _ in individuals if g == Gender.FEMALE]
    male_dpis = [dpi for _, g, dpi, _ in individuals if g == Gender.MALE]
    
    return {
        "n_individuals": len(individuals),
        "n_female": len([g for _, g, _, _ in individuals if g == Gender.FEMALE]),
        "n_male": len([g for _, g, _, _ in individuals if g == Gender.MALE]),
        "oges_basic": oges.calculate_basic_oges(),
        "oges_eas_adjusted": oges.calculate_eas_adjusted_oges(),
        "hierarchical_gender_power_gap": sum(male_dpis) - sum(female_dpis),
        "mean_dpi": np.mean(dpis),
        "mean_sci": np.mean(scis),
        "mean_eas": np.mean(eass),
        "mean_apg": np.mean(apgs),
        "std_dpi": np.std(dpis),
        "std_sci": np.std(scis),
        "female_mean_dpi": np.mean(female_dpis) if female_dpis else 0,
        "male_mean_dpi": np.mean(male_dpis) if male_dpis else 0,
        "gender_breakdown": oges.gender_breakdown(),
    }


class MetricVisualizationData(BaseModel):
    """Data structure for visualization outputs."""
    metric_name: str
    values: List[float]
    labels: List[str]
    gender_colors: Dict[str, str] = Field(default_factory=lambda: {
        "female": "#E91E63",
        "male": "#2196F3",
        "transgender": "#9C27B0",
        "non_binary": "#FF9800",
    })
    
    def for_bar_chart(self) -> Dict[str, Any]:
        """Format data for bar chart."""
        return {
            "x": self.labels,
            "y": self.values,
            "type": "bar",
            "name": self.metric_name,
        }
    
    def for_radar_chart(self) -> Dict[str, Any]:
        """Format data for radar/spider chart."""
        return {
            "r": self.values + [self.values[0]],  # Close the polygon
            "theta": self.labels + [self.labels[0]],
            "type": "scatterpolar",
            "fill": "toself",
            "name": self.metric_name,
        }
