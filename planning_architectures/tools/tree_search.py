from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .base_tool import BaseTool, ToolResult


class BeamSearchTool(BaseTool):
    """Beam search algorithm for selecting best plans from candidates.
    
    Implements a tree search strategy (F in the paper's formulation):
    p* = select(E, g, P; Θ, F) where F is a search strategy like BeamSearch
    """

    def __init__(self, tool_name: str = "beam_search", beam_width: int = 2) -> None:
        super().__init__(tool_name)
        self.beam_width = beam_width

    def _run(
        self,
        *,
        candidates: List[Dict[str, Any]],
        scores: List[float],
        expand_fn: Optional[callable] = None,
    ) -> ToolResult:
        """
        Perform beam search over candidates.
        
        Args:
            candidates: List of candidate solutions
            scores: Corresponding scores for each candidate
            expand_fn: Optional function to expand candidates (for iterative refinement)
        
        Returns:
            ToolResult with selected candidate index and search trace
        """
        if not candidates or len(candidates) != len(scores):
            return ToolResult(
                success=False,
                error="Candidates and scores must be non-empty and equal length",
            )

        # Initialize beam with all candidates ranked by score
        beam: List[Tuple[int, float, int]] = [
            (idx, score, 0)  # (candidate_idx, score, depth)
            for idx, score in enumerate(scores)
        ]
        beam.sort(key=lambda x: x[1], reverse=True)
        beam = beam[: self.beam_width]

        search_trace: List[Dict[str, Any]] = []
        iteration = 0

        while beam and iteration < 5:  # Limit iterations to prevent infinite loops
            iteration += 1
            current_beam = beam[:]
            next_beam: List[Tuple[int, float, int]] = []
            
            for candidate_idx, current_score, depth in current_beam:
                trace_entry = {
                    "iteration": iteration,
                    "candidate_index": candidate_idx,
                    "score": current_score,
                    "depth": depth,
                }
                search_trace.append(trace_entry)

            # Keep best candidate from current beam
            if beam:
                best_idx, best_score, _ = beam[0]
                
                return ToolResult(
                    success=True,
                    data=best_idx,
                    metadata={
                        "beam_width": self.beam_width,
                        "selected_index": best_idx,
                        "best_score": best_score,
                        "iterations": iteration,
                        "search_trace": search_trace,
                    },
                )

        # Fallback: return best from final beam
        if beam:
            best_idx, best_score, _ = max(beam, key=lambda x: x[1])
            return ToolResult(
                success=True,
                data=best_idx,
                metadata={
                    "beam_width": self.beam_width,
                    "selected_index": best_idx,
                    "best_score": best_score,
                    "iterations": iteration,
                    "search_trace": search_trace,
                },
            )

        return ToolResult(success=False, error="Beam search failed to select candidate")


class MonteCarloTreeSearchTool(BaseTool):
    """Monte Carlo Tree Search for plan selection.
    
    Implements a more sophisticated tree search strategy suitable for
    complex decision spaces with uncertainty.
    """

    def __init__(
        self, tool_name: str = "mcts", num_simulations: int = 10, exploration_constant: float = 1.4
    ) -> None:
        super().__init__(tool_name)
        self.num_simulations = num_simulations
        self.exploration_constant = exploration_constant

    def _run(
        self,
        *,
        candidates: List[Dict[str, Any]],
        scores: List[float],
    ) -> ToolResult:
        """
        Perform Monte Carlo Tree Search over candidates.
        
        Args:
            candidates: List of candidate solutions
            scores: Corresponding scores/rewards for each candidate
        
        Returns:
            ToolResult with selected candidate index and MCTS statistics
        """
        if not candidates or len(candidates) != len(scores):
            return ToolResult(
                success=False,
                error="Candidates and scores must be non-empty and equal length",
            )

        # Track visit counts and cumulative rewards
        visit_counts: List[int] = [1] * len(candidates)
        cumulative_rewards: List[float] = list(scores)
        mcts_trace: List[Dict[str, Any]] = []

        for simulation in range(self.num_simulations):
            # Selection/UCB phase: select candidate with best UCB value
            best_idx = 0
            best_ucb = float("-inf")

            for idx in range(len(candidates)):
                exploitation = cumulative_rewards[idx] / visit_counts[idx]
                exploration = (
                    self.exploration_constant
                    * (len(candidates) ** 0.5)
                    / visit_counts[idx]
                )
                ucb_value = exploitation + exploration
                
                if ucb_value > best_ucb:
                    best_ucb = ucb_value
                    best_idx = idx

            # Simulate (in this case, use known score as reward signal)
            reward = scores[best_idx]

            # Backup: update statistics
            visit_counts[best_idx] += 1
            cumulative_rewards[best_idx] += reward

            trace_entry = {
                "simulation": simulation + 1,
                "selected_index": best_idx,
                "ucb_value": best_ucb,
                "reward": reward,
                "visit_count": visit_counts[best_idx],
                "avg_reward": cumulative_rewards[best_idx] / visit_counts[best_idx],
            }
            mcts_trace.append(trace_entry)

        # Return candidate with highest average reward
        best_idx = max(range(len(candidates)), 
                      key=lambda i: cumulative_rewards[i] / visit_counts[i])

        return ToolResult(
            success=True,
            data=best_idx,
            metadata={
                "num_simulations": self.num_simulations,
                "exploration_constant": self.exploration_constant,
                "selected_index": best_idx,
                "final_visit_counts": visit_counts,
                "final_rewards": cumulative_rewards,
                "mcts_trace": mcts_trace,
            },
        )
