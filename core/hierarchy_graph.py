"""
Hierarchy Graph Module

This module implements graph-based representation of organizational
hierarchies for analyzing power flow and decision transmission patterns.

Using NetworkX for graph operations, this module enables:
- Modeling hierarchical structures as directed graphs
- Computing power centrality and influence metrics
- Visualizing power flow patterns
- Identifying bottlenecks in decision transmission
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field

from .decision_power import DecisionPowerIndex, Gender, OrganizationType


class PositionNode(BaseModel):
    """A node in the hierarchy graph representing a position."""
    node_id: str
    position_title: str
    hierarchical_level: int = Field(ge=1)  # 1 = top
    position_weight: float = Field(ge=0, le=100)
    current_holder_gender: Optional[Gender] = None
    current_holder_id: Optional[str] = None
    dpi: Optional[float] = None
    sci: Optional[float] = None
    department: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for graph attribute."""
        return {
            "position_title": self.position_title,
            "hierarchical_level": self.hierarchical_level,
            "position_weight": self.position_weight,
            "gender": self.current_holder_gender.value if self.current_holder_gender else None,
            "holder_id": self.current_holder_id,
            "dpi": self.dpi,
            "sci": self.sci,
            "department": self.department,
            **self.metadata,
        }


class PowerFlowEdge(BaseModel):
    """An edge representing decision flow between positions."""
    source_id: str
    target_id: str
    decision_transmission_ratio: float = Field(ge=0, le=1)
    decision_types: List[str] = Field(default_factory=list)
    edge_weight: float = Field(default=1.0)  # For weighted analysis
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for graph attribute."""
        return {
            "dtr": self.decision_transmission_ratio,
            "decision_types": self.decision_types,
            "weight": self.edge_weight,
            **self.metadata,
        }


class HierarchyGraph:
    """
    Graph representation of organizational hierarchy.
    
    Nodes = Positions
    Edges = Decision flow relationships
    
    The graph is directed (decisions flow from higher to lower positions)
    and weighted (by decision transmission ratio).
    """
    
    def __init__(
        self,
        organization_id: str,
        organization_name: str,
        organization_type: OrganizationType
    ):
        self.organization_id = organization_id
        self.organization_name = organization_name
        self.organization_type = organization_type
        self.graph = nx.DiGraph()
        self._nodes: Dict[str, PositionNode] = {}
        self._edges: Dict[Tuple[str, str], PowerFlowEdge] = {}
    
    def add_position(self, node: PositionNode) -> None:
        """Add a position node to the hierarchy."""
        self._nodes[node.node_id] = node
        self.graph.add_node(node.node_id, **node.to_dict())
    
    def add_power_flow(self, edge: PowerFlowEdge) -> None:
        """Add a power flow edge between positions."""
        if edge.source_id not in self._nodes:
            raise ValueError(f"Source node {edge.source_id} not in graph")
        if edge.target_id not in self._nodes:
            raise ValueError(f"Target node {edge.target_id} not in graph")
        
        self._edges[(edge.source_id, edge.target_id)] = edge
        self.graph.add_edge(edge.source_id, edge.target_id, **edge.to_dict())
    
    def connect_hierarchy(self, supervisor_id: str, subordinate_id: str, dtr: float = 0.8) -> None:
        """Convenience method to connect supervisor and subordinate."""
        edge = PowerFlowEdge(
            source_id=supervisor_id,
            target_id=subordinate_id,
            decision_transmission_ratio=dtr,
        )
        self.add_power_flow(edge)
    
    # =========================================================================
    # Power Analysis
    # =========================================================================
    
    def calculate_power_centrality(self) -> Dict[str, float]:
        """
        Calculate power centrality for each position.
        
        Uses weighted in-degree and out-degree to measure
        how much power flows through each position.
        """
        centrality = {}
        for node_id in self.graph.nodes():
            # Weight by position weight and DTR
            in_power = sum(
                self.graph.nodes[pred].get("position_weight", 50) *
                self.graph.edges[pred, node_id].get("dtr", 0.8)
                for pred in self.graph.predecessors(node_id)
            )
            out_power = sum(
                self.graph.edges[node_id, succ].get("dtr", 0.8)
                for succ in self.graph.successors(node_id)
            )
            
            node_weight = self.graph.nodes[node_id].get("position_weight", 50)
            centrality[node_id] = node_weight * (1 + out_power) / (1 + in_power) if in_power > 0 else node_weight
        
        # Normalize
        max_centrality = max(centrality.values()) if centrality else 1
        return {k: v / max_centrality for k, v in centrality.items()}
    
    def calculate_decision_reach(self, source_id: str) -> Dict[str, float]:
        """
        Calculate how much of a position's decisions reach each other position.
        
        Returns cumulative DTR to each reachable node.
        """
        if source_id not in self._nodes:
            raise ValueError(f"Node {source_id} not in graph")
        
        reach = {source_id: 1.0}  # Self reaches with 100%
        
        # BFS with cumulative DTR
        queue = [source_id]
        visited = {source_id}
        
        while queue:
            current = queue.pop(0)
            current_reach = reach[current]
            
            for successor in self.graph.successors(current):
                edge_dtr = self.graph.edges[current, successor].get("dtr", 0.8)
                cumulative = current_reach * edge_dtr
                
                if successor not in reach or cumulative > reach[successor]:
                    reach[successor] = cumulative
                
                if successor not in visited:
                    visited.add(successor)
                    queue.append(successor)
        
        return reach
    
    def calculate_gender_power_distribution(self) -> Dict[str, float]:
        """
        Calculate power distribution by gender across the hierarchy.
        """
        gender_power = {g.value: 0.0 for g in Gender}
        total_power = 0.0
        
        for node_id, node in self._nodes.items():
            power = node.position_weight / 100.0
            if node.dpi is not None:
                power = node.dpi
            
            total_power += power
            
            if node.current_holder_gender:
                gender_power[node.current_holder_gender.value] += power
        
        # Normalize to proportions
        if total_power > 0:
            return {g: p / total_power for g, p in gender_power.items()}
        return gender_power
    
    def identify_power_bottlenecks(self, threshold: float = 0.5) -> List[str]:
        """
        Identify positions where power transmission is significantly reduced.
        
        Returns nodes where incoming DTR is much higher than outgoing DTR,
        suggesting decision dilution.
        """
        bottlenecks = []
        
        for node_id in self.graph.nodes():
            in_dtrs = [
                self.graph.edges[pred, node_id].get("dtr", 0.8)
                for pred in self.graph.predecessors(node_id)
            ]
            out_dtrs = [
                self.graph.edges[node_id, succ].get("dtr", 0.8)
                for succ in self.graph.successors(node_id)
            ]
            
            if in_dtrs and out_dtrs:
                avg_in = np.mean(in_dtrs)
                avg_out = np.mean(out_dtrs)
                
                if avg_out < avg_in * threshold:
                    bottlenecks.append(node_id)
        
        return bottlenecks
    
    def get_level_statistics(self) -> Dict[int, Dict[str, Any]]:
        """Get statistics by hierarchical level."""
        level_stats = {}
        
        for node_id, node in self._nodes.items():
            level = node.hierarchical_level
            if level not in level_stats:
                level_stats[level] = {
                    "count": 0,
                    "female_count": 0,
                    "male_count": 0,
                    "total_weight": 0,
                    "female_weight": 0,
                    "positions": [],
                }
            
            stats = level_stats[level]
            stats["count"] += 1
            stats["total_weight"] += node.position_weight
            stats["positions"].append(node.position_title)
            
            if node.current_holder_gender == Gender.FEMALE:
                stats["female_count"] += 1
                stats["female_weight"] += node.position_weight
            elif node.current_holder_gender == Gender.MALE:
                stats["male_count"] += 1
        
        # Calculate percentages
        for level, stats in level_stats.items():
            if stats["count"] > 0:
                stats["female_percentage"] = stats["female_count"] / stats["count"] * 100
                stats["female_power_share"] = (
                    stats["female_weight"] / stats["total_weight"] * 100
                    if stats["total_weight"] > 0 else 0
                )
        
        return level_stats
    
    # =========================================================================
    # Graph Queries
    # =========================================================================
    
    def get_reporting_chain(self, node_id: str) -> List[str]:
        """Get the chain of supervisors above a position."""
        chain = []
        current = node_id
        
        while True:
            predecessors = list(self.graph.predecessors(current))
            if not predecessors:
                break
            # Assume single primary supervisor
            supervisor = predecessors[0]
            chain.append(supervisor)
            current = supervisor
        
        return chain
    
    def get_subordinates(self, node_id: str, depth: int = 1) -> Set[str]:
        """Get all subordinates up to specified depth."""
        subordinates = set()
        current_level = {node_id}
        
        for _ in range(depth):
            next_level = set()
            for current in current_level:
                for succ in self.graph.successors(current):
                    subordinates.add(succ)
                    next_level.add(succ)
            current_level = next_level
            if not current_level:
                break
        
        return subordinates
    
    def get_nodes_by_gender(self, gender: Gender) -> List[PositionNode]:
        """Get all positions held by a specific gender."""
        return [
            node for node in self._nodes.values()
            if node.current_holder_gender == gender
        ]
    
    def get_nodes_by_level(self, level: int) -> List[PositionNode]:
        """Get all positions at a specific hierarchical level."""
        return [
            node for node in self._nodes.values()
            if node.hierarchical_level == level
        ]
    
    # =========================================================================
    # Visualization Data
    # =========================================================================
    
    def to_visualization_data(self) -> Dict[str, Any]:
        """
        Export graph data for visualization libraries.
        
        Returns data compatible with Plotly/D3.js tree layout.
        """
        nodes = []
        for node_id, node in self._nodes.items():
            nodes.append({
                "id": node_id,
                "label": node.position_title,
                "level": node.hierarchical_level,
                "weight": node.position_weight,
                "gender": node.current_holder_gender.value if node.current_holder_gender else None,
                "dpi": node.dpi,
                "sci": node.sci,
            })
        
        edges = []
        for (source, target), edge in self._edges.items():
            edges.append({
                "source": source,
                "target": target,
                "dtr": edge.decision_transmission_ratio,
                "weight": edge.edge_weight,
            })
        
        return {
            "nodes": nodes,
            "edges": edges,
            "organization": {
                "id": self.organization_id,
                "name": self.organization_name,
                "type": self.organization_type.value,
            },
        }
    
    def to_plantuml(self) -> str:
        """Generate PlantUML diagram code for the hierarchy."""
        lines = ["@startuml", f"title {self.organization_name} Hierarchy", ""]
        
        # Color coding by gender
        gender_colors = {
            Gender.FEMALE: "#FFB6C1",  # Light pink
            Gender.MALE: "#ADD8E6",     # Light blue
            None: "#D3D3D3",            # Light gray
        }
        
        # Define nodes with colors
        for node_id, node in self._nodes.items():
            color = gender_colors.get(node.current_holder_gender, "#D3D3D3")
            label = node.position_title
            if node.dpi is not None:
                label += f"\\nDPI: {node.dpi:.2f}"
            lines.append(f'rectangle "{label}" as {node_id} {color}')
        
        lines.append("")
        
        # Define edges with DTR labels
        for (source, target), edge in self._edges.items():
            label = f"DTR: {edge.decision_transmission_ratio:.2f}"
            lines.append(f"{source} --> {target} : {label}")
        
        lines.append("@enduml")
        return "\n".join(lines)
    
    # =========================================================================
    # Metrics Summary
    # =========================================================================
    
    def calculate_summary_metrics(self) -> Dict[str, Any]:
        """Calculate comprehensive summary metrics for the organization."""
        level_stats = self.get_level_statistics()
        power_distribution = self.calculate_gender_power_distribution()
        bottlenecks = self.identify_power_bottlenecks()
        
        return {
            "organization_id": self.organization_id,
            "organization_name": self.organization_name,
            "organization_type": self.organization_type.value,
            "total_positions": len(self._nodes),
            "total_power_flows": len(self._edges),
            "hierarchical_levels": len(level_stats),
            "gender_power_distribution": power_distribution,
            "power_bottleneck_count": len(bottlenecks),
            "power_bottlenecks": bottlenecks,
            "level_statistics": level_stats,
        }
    
    def __repr__(self) -> str:
        return (
            f"<HierarchyGraph(org={self.organization_name}, "
            f"nodes={len(self._nodes)}, edges={len(self._edges)})>"
        )


# =========================================================================
# Factory Functions
# =========================================================================

def create_corporate_hierarchy(
    company_name: str,
    board_members: List[Tuple[str, Gender]],
    c_suite: List[Tuple[str, str, Gender]],  # (id, title, gender)
    departments: Dict[str, List[Tuple[str, str, Gender, int]]],  # dept -> [(id, title, gender, level)]
) -> HierarchyGraph:
    """
    Factory function to create a typical corporate hierarchy graph.
    """
    graph = HierarchyGraph(
        organization_id=f"corp_{company_name.lower().replace(' ', '_')}",
        organization_name=company_name,
        organization_type=OrganizationType.CORPORATE_LARGE,
    )
    
    # Add board members (level 1)
    board_node_ids = []
    for member_id, gender in board_members:
        node = PositionNode(
            node_id=member_id,
            position_title="Board Director",
            hierarchical_level=1,
            position_weight=95,
            current_holder_gender=gender,
            current_holder_id=member_id,
        )
        graph.add_position(node)
        board_node_ids.append(member_id)
    
    # Add C-Suite (level 2)
    c_suite_ids = []
    for exec_id, title, gender in c_suite:
        node = PositionNode(
            node_id=exec_id,
            position_title=title,
            hierarchical_level=2,
            position_weight=90 if title == "CEO" else 80,
            current_holder_gender=gender,
            current_holder_id=exec_id,
        )
        graph.add_position(node)
        c_suite_ids.append(exec_id)
        
        # Connect to board
        for board_id in board_node_ids:
            graph.connect_hierarchy(board_id, exec_id, dtr=0.9)
    
    # Add department hierarchies
    for dept_name, positions in departments.items():
        dept_head_id = None
        for pos_id, title, gender, level in positions:
            # Levels: 3=Director, 4=Manager, 5=Team Lead, 6=Staff
            weights = {3: 70, 4: 50, 5: 35, 6: 20}
            
            node = PositionNode(
                node_id=pos_id,
                position_title=title,
                hierarchical_level=level,
                position_weight=weights.get(level, 30),
                current_holder_gender=gender,
                current_holder_id=pos_id,
                department=dept_name,
            )
            graph.add_position(node)
            
            if level == 3:  # Department head
                dept_head_id = pos_id
                # Connect to C-Suite
                for c_id in c_suite_ids:
                    graph.connect_hierarchy(c_id, pos_id, dtr=0.85)
            elif dept_head_id:
                # Connect to department head (simplified)
                graph.connect_hierarchy(dept_head_id, pos_id, dtr=0.75)
    
    return graph


def create_panchayat_hierarchy(
    panchayat_name: str,
    sarpanch: Tuple[str, Gender],
    up_sarpanch: Tuple[str, Gender],
    panch_members: List[Tuple[str, Gender]],
    secretary: Tuple[str, Gender],
) -> HierarchyGraph:
    """
    Factory function to create a Panchayat hierarchy graph.
    """
    graph = HierarchyGraph(
        organization_id=f"panchayat_{panchayat_name.lower().replace(' ', '_')}",
        organization_name=f"{panchayat_name} Gram Panchayat",
        organization_type=OrganizationType.PANCHAYAT,
    )
    
    # Sarpanch
    sarpanch_node = PositionNode(
        node_id=sarpanch[0],
        position_title="Sarpanch",
        hierarchical_level=1,
        position_weight=100,
        current_holder_gender=sarpanch[1],
        current_holder_id=sarpanch[0],
    )
    graph.add_position(sarpanch_node)
    
    # Up-Sarpanch
    up_sarpanch_node = PositionNode(
        node_id=up_sarpanch[0],
        position_title="Up-Sarpanch",
        hierarchical_level=2,
        position_weight=85,
        current_holder_gender=up_sarpanch[1],
        current_holder_id=up_sarpanch[0],
    )
    graph.add_position(up_sarpanch_node)
    graph.connect_hierarchy(sarpanch[0], up_sarpanch[0], dtr=0.9)
    
    # Panch members
    for panch_id, panch_gender in panch_members:
        panch_node = PositionNode(
            node_id=panch_id,
            position_title="Panch",
            hierarchical_level=2,
            position_weight=60,
            current_holder_gender=panch_gender,
            current_holder_id=panch_id,
        )
        graph.add_position(panch_node)
        graph.connect_hierarchy(sarpanch[0], panch_id, dtr=0.8)
    
    # Secretary (administrative)
    secretary_node = PositionNode(
        node_id=secretary[0],
        position_title="Secretary",
        hierarchical_level=3,
        position_weight=50,
        current_holder_gender=secretary[1],
        current_holder_id=secretary[0],
    )
    graph.add_position(secretary_node)
    graph.connect_hierarchy(sarpanch[0], secretary[0], dtr=0.7)
    
    return graph
