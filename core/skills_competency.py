"""
Skills-Competency Index (SCI) Calculations

This module implements the multidimensional skills and competency
measurement framework, capturing capabilities that may or may not
translate into decision-making power.

The Skills-Competency Index is defined as:
    SCI = Σ(skill_weight × proficiency) / Σ(skill_weight)

Key insight: Power ≠ Skill. A woman may possess skills but lack power
to exercise them, or hold power but lack domain skills. This module
captures the skills dimension to complement the power dimension (DPI).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field, validator


class SkillCategory(str, Enum):
    """Categories of skills measured in the SCI."""
    DIGITAL = "digital"  # ICT, Internet, Mobile skills
    FINANCIAL = "financial"  # Banking, Investment, Budgeting
    LITERACY = "literacy"  # Formal education, Functional literacy
    SOCIAL_CAPITAL = "social_capital"  # Networks, Mobility, Voice
    DOMAIN_EXPERTISE = "domain_expertise"  # Agriculture, Business, Profession


class DigitalSkillLevel(str, Enum):
    """Levels of digital skill proficiency (aligned with NSS 80th Round)."""
    NONE = "none"  # Cannot use digital devices
    BASIC = "basic"  # Can make calls, send SMS
    INTERMEDIATE = "intermediate"  # Can use internet, apps
    ADVANCED = "advanced"  # Can use internet for transactions, work
    EXPERT = "expert"  # Can create digital content, code


class FinancialSkillLevel(str, Enum):
    """Levels of financial literacy and capability."""
    NONE = "none"  # No engagement with formal finance
    BASIC = "basic"  # Has bank account, basic understanding
    INTERMEDIATE = "intermediate"  # Manages household budget, savings
    ADVANCED = "advanced"  # Investment decisions, loan management
    EXPERT = "expert"  # Complex financial planning, business finance


class SkillMeasurement(BaseModel):
    """A single skill measurement."""
    category: SkillCategory
    skill_name: str
    proficiency: float = Field(ge=0, le=1)  # 0-1 proficiency score
    weight: float = Field(default=1.0, ge=0)  # Importance weight
    data_source: Optional[str] = None  # e.g., "NFHS-5", "NSS-80"
    confidence: float = Field(default=0.8, ge=0, le=1)  # Measurement confidence


class DigitalAccessMetrics(BaseModel):
    """
    Digital access and usage metrics for Internet Decision Capacity.
    Aligned with NSS 80th Round (2025) telecom survey.
    """
    has_mobile: bool = False
    has_smartphone: bool = False
    has_internet_access: bool = False
    internet_usage_frequency: str = "never"  # never, rarely, weekly, daily
    primary_internet_use: List[str] = Field(default_factory=list)
    can_transact_online: bool = False
    social_media_active: bool = False
    
    def access_score(self) -> float:
        """Calculate digital access score (0-1)."""
        score = 0.0
        if self.has_mobile:
            score += 0.1
        if self.has_smartphone:
            score += 0.2
        if self.has_internet_access:
            score += 0.2
        
        freq_scores = {"never": 0, "rarely": 0.1, "weekly": 0.2, "daily": 0.3}
        score += freq_scores.get(self.internet_usage_frequency, 0)
        
        if self.can_transact_online:
            score += 0.1
        if self.social_media_active:
            score += 0.1
        
        return min(1.0, score)


class DigitalSkillsMetrics(BaseModel):
    """
    Digital skills assessment aligned with NSS 80th Round indicators.
    """
    can_make_calls: bool = True
    can_send_sms: bool = False
    can_browse_internet: bool = False
    can_use_apps: bool = False
    can_use_email: bool = False
    can_do_online_transactions: bool = False
    can_create_content: bool = False
    can_participate_online_meetings: bool = False
    
    def skills_score(self) -> float:
        """Calculate digital skills score (0-1)."""
        skills = [
            (self.can_make_calls, 0.05),
            (self.can_send_sms, 0.1),
            (self.can_browse_internet, 0.15),
            (self.can_use_apps, 0.15),
            (self.can_use_email, 0.15),
            (self.can_do_online_transactions, 0.2),
            (self.can_create_content, 0.1),
            (self.can_participate_online_meetings, 0.1),
        ]
        return sum(weight for has_skill, weight in skills if has_skill)


class DecisionAutonomyMetrics(BaseModel):
    """
    Decision autonomy metrics measuring freedom to act on digital capabilities.
    """
    can_use_phone_freely: bool = False
    can_access_internet_without_permission: bool = False
    can_make_online_purchases: bool = False
    can_engage_on_social_media: bool = False
    can_communicate_with_outsiders: bool = False
    has_privacy_on_device: bool = False
    
    def autonomy_score(self) -> float:
        """Calculate decision autonomy score (0-1)."""
        autonomies = [
            self.can_use_phone_freely,
            self.can_access_internet_without_permission,
            self.can_make_online_purchases,
            self.can_engage_on_social_media,
            self.can_communicate_with_outsiders,
            self.has_privacy_on_device,
        ]
        return sum(autonomies) / len(autonomies)


class InternetDecisionCapacity(BaseModel):
    """
    Internet Decision Capacity (IDC) measures women's capacity to make
    or influence decisions via the internet.
    
    IDC = digital_access × digital_skills × decision_autonomy
    
    This captures the multiplicative nature of these factors: having
    access without skills or autonomy results in low effective capacity.
    """
    individual_id: str
    digital_access: DigitalAccessMetrics
    digital_skills: DigitalSkillsMetrics
    decision_autonomy: DecisionAutonomyMetrics
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    def calculate(self) -> float:
        """Calculate Internet Decision Capacity."""
        access = self.digital_access.access_score()
        skills = self.digital_skills.skills_score()
        autonomy = self.decision_autonomy.autonomy_score()
        
        # Multiplicative model: all three factors needed
        return access * skills * autonomy
    
    @property
    def idc(self) -> float:
        """Convenience property for IDC value."""
        return self.calculate()
    
    def detailed_breakdown(self) -> Dict[str, float]:
        """Return detailed breakdown of IDC components."""
        return {
            "digital_access_score": self.digital_access.access_score(),
            "digital_skills_score": self.digital_skills.skills_score(),
            "decision_autonomy_score": self.decision_autonomy.autonomy_score(),
            "idc": self.idc,
        }


class SkillsCompetencyIndex(BaseModel):
    """
    The Skills-Competency Index (SCI) aggregates multiple skill measurements
    into a single competency score.
    
    SCI = Σ(skill_weight × proficiency × confidence) / Σ(skill_weight)
    
    This captures overall capability independent of power/position.
    """
    individual_id: str
    skills: List[SkillMeasurement] = Field(default_factory=list)
    internet_capacity: Optional[InternetDecisionCapacity] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    def calculate(self) -> float:
        """Calculate the Skills-Competency Index."""
        if not self.skills:
            return 0.0
        
        weighted_sum = sum(
            s.weight * s.proficiency * s.confidence
            for s in self.skills
        )
        weight_sum = sum(s.weight for s in self.skills)
        
        base_sci = weighted_sum / weight_sum if weight_sum > 0 else 0.0
        
        # Optionally incorporate IDC as a skill dimension
        if self.internet_capacity:
            # Weight IDC as equivalent to one skill category
            idc = self.internet_capacity.idc
            return (base_sci * len(self.skills) + idc) / (len(self.skills) + 1)
        
        return base_sci
    
    @property
    def sci(self) -> float:
        """Convenience property for SCI value."""
        return self.calculate()
    
    def by_category(self) -> Dict[SkillCategory, float]:
        """Calculate SCI breakdown by skill category."""
        categories = {}
        for category in SkillCategory:
            cat_skills = [s for s in self.skills if s.category == category]
            if cat_skills:
                weighted_sum = sum(s.weight * s.proficiency * s.confidence for s in cat_skills)
                weight_sum = sum(s.weight for s in cat_skills)
                categories[category] = weighted_sum / weight_sum if weight_sum > 0 else 0.0
            else:
                categories[category] = 0.0
        return categories
    
    def detailed_breakdown(self) -> Dict[str, Any]:
        """Return detailed breakdown of SCI components."""
        return {
            "overall_sci": self.sci,
            "skills_count": len(self.skills),
            "category_breakdown": {
                cat.value: score for cat, score in self.by_category().items()
            },
            "has_internet_capacity": self.internet_capacity is not None,
            "idc": self.internet_capacity.idc if self.internet_capacity else None,
        }


def calculate_sci(
    skill_measurements: List[Dict[str, Any]],
    digital_metrics: Optional[Dict[str, Any]] = None
) -> float:
    """
    Convenience function to calculate SCI from raw values.
    
    Args:
        skill_measurements: List of dicts with 'category', 'proficiency', 'weight'
        digital_metrics: Optional digital access/skills/autonomy metrics
    
    Returns:
        SCI value (0-1)
    """
    skills = [
        SkillMeasurement(
            category=SkillCategory(m.get("category", "domain_expertise")),
            skill_name=m.get("skill_name", "unnamed"),
            proficiency=m.get("proficiency", 0.5),
            weight=m.get("weight", 1.0),
            confidence=m.get("confidence", 0.8),
        )
        for m in skill_measurements
    ]
    
    internet_capacity = None
    if digital_metrics:
        internet_capacity = InternetDecisionCapacity(
            individual_id="temp",
            digital_access=DigitalAccessMetrics(**digital_metrics.get("access", {})),
            digital_skills=DigitalSkillsMetrics(**digital_metrics.get("skills", {})),
            decision_autonomy=DecisionAutonomyMetrics(**digital_metrics.get("autonomy", {})),
        )
    
    sci = SkillsCompetencyIndex(
        individual_id="temp",
        skills=skills,
        internet_capacity=internet_capacity,
    )
    
    return sci.calculate()


def calculate_idc(
    has_mobile: bool = False,
    has_smartphone: bool = False,
    has_internet: bool = False,
    internet_frequency: str = "never",
    can_transact: bool = False,
    can_browse: bool = False,
    can_use_apps: bool = False,
    has_phone_freedom: bool = False,
    has_internet_freedom: bool = False,
) -> float:
    """
    Convenience function to calculate IDC from survey-like inputs.
    
    Returns:
        IDC value (0-1)
    """
    access = DigitalAccessMetrics(
        has_mobile=has_mobile,
        has_smartphone=has_smartphone,
        has_internet_access=has_internet,
        internet_usage_frequency=internet_frequency,
        can_transact_online=can_transact,
    )
    
    skills = DigitalSkillsMetrics(
        can_browse_internet=can_browse,
        can_use_apps=can_use_apps,
        can_do_online_transactions=can_transact,
    )
    
    autonomy = DecisionAutonomyMetrics(
        can_use_phone_freely=has_phone_freedom,
        can_access_internet_without_permission=has_internet_freedom,
        can_make_online_purchases=can_transact and has_internet_freedom,
    )
    
    idc = InternetDecisionCapacity(
        individual_id="temp",
        digital_access=access,
        digital_skills=skills,
        decision_autonomy=autonomy,
    )
    
    return idc.calculate()


# Default skill weights by category (sum to 1.0)
DEFAULT_SKILL_WEIGHTS = {
    SkillCategory.DIGITAL: 0.20,
    SkillCategory.FINANCIAL: 0.25,
    SkillCategory.LITERACY: 0.20,
    SkillCategory.SOCIAL_CAPITAL: 0.15,
    SkillCategory.DOMAIN_EXPERTISE: 0.20,
}


class SkillAssessmentTemplate:
    """
    Template for creating standardized skill assessments
    aligned with available data sources.
    """
    
    @staticmethod
    def from_nfhs5() -> List[SkillMeasurement]:
        """
        Create skill measurements based on NFHS-5 available indicators.
        """
        return [
            SkillMeasurement(
                category=SkillCategory.LITERACY,
                skill_name="formal_education",
                proficiency=0.0,  # To be filled
                weight=1.0,
                data_source="NFHS-5",
            ),
            SkillMeasurement(
                category=SkillCategory.FINANCIAL,
                skill_name="bank_account_ownership",
                proficiency=0.0,
                weight=0.8,
                data_source="NFHS-5",
            ),
            SkillMeasurement(
                category=SkillCategory.DIGITAL,
                skill_name="mobile_phone_ownership",
                proficiency=0.0,
                weight=0.6,
                data_source="NFHS-5",
            ),
            SkillMeasurement(
                category=SkillCategory.SOCIAL_CAPITAL,
                skill_name="mobility_autonomy",
                proficiency=0.0,
                weight=1.0,
                data_source="NFHS-5",
            ),
        ]
    
    @staticmethod
    def from_nss80() -> List[SkillMeasurement]:
        """
        Create skill measurements based on NSS 80th Round ICT survey.
        """
        return [
            SkillMeasurement(
                category=SkillCategory.DIGITAL,
                skill_name="internet_usage",
                proficiency=0.0,
                weight=1.0,
                data_source="NSS-80",
            ),
            SkillMeasurement(
                category=SkillCategory.DIGITAL,
                skill_name="ict_skills",
                proficiency=0.0,
                weight=1.2,
                data_source="NSS-80",
            ),
            SkillMeasurement(
                category=SkillCategory.DIGITAL,
                skill_name="online_transactions",
                proficiency=0.0,
                weight=0.8,
                data_source="NSS-80",
            ),
        ]
