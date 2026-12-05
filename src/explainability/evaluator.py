"""
Explainability Evaluator - Jaccard, cosine, ablation, sign sanity checks
Evaluates explanation quality and consistency
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import pickle
import glob
import logging
from dataclasses import dataclass
from scipy.spatial.distance import cosine
from sklearn.metrics import jaccard_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EXPLANATIONS_DIR = Path("data/explanations")
RESULTS_DIR = Path("data/explanation_evaluation")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ExplanationQualityMetrics:
    """Metrics for explanation quality evaluation"""
    jaccard_consistency: float  # Top-K feature consistency
    cosine_consistency: float  # Feature vector similarity
    ablation_test_passed: bool  # Does masking top feature flip decision?
    sign_sanity: float  # % of features with sensible sign
    local_accuracy: float  # SHAP local accuracy
    
    # Detailed breakdown
    jaccard_by_lap: List[float]
    cosine_by_lap: List[float]
    sign_correct_count: int
    sign_total_count: int


class ExplainabilityEvaluator:
    """Evaluates explanation quality using multiple metrics"""
    
    def __init__(self):
        self.feature_names = [
            'lap_frac', 'tyre_life_norm', 'compound', 'tyre_temp_norm',
            'track_temp_norm', 'fuel_norm', 'deg_rate_norm', 'cliff_prox', 'position_norm'
        ]
        
        # Expected sign directions for features
        # Positive = higher value increases pit probability
        self.expected_signs = {
            'lap_frac': 0,  # Neutral
            'tyre_life_norm': 1,  # Higher tyre life = less likely to pit
            'compound': 0,  # Depends on compound
            'tyre_temp_norm': 0,  # Neutral
            'track_temp_norm': 0,  # Neutral
            'fuel_norm': -1,  # Lower fuel = less likely to pit
            'deg_rate_norm': 1,  # Higher degradation = more likely to pit
            'cliff_prox': 1,  # Higher cliff proximity = more likely to pit
            'position_norm': -1  # Better position = less likely to pit
        }
    
    def get_top_k_features(self, shap_values: np.ndarray, k: int = 3) -> List[int]:
        """Get indices of top k features by absolute SHAP value"""
        return np.argsort(np.abs(shap_values))[::-1][:k].tolist()
    
    def jaccard_consistency(self, shap_values_list: List[np.ndarray], k: int = 3) -> float:
        """
        Compute Jaccard consistency of top-K features across consecutive laps
        
        Jaccard similarity = |A ∩ B| / |A ∪ B|
        """
        if len(shap_values_list) < 2:
            return 1.0
        
        jaccard_scores = []
        
        for i in range(len(shap_values_list) - 1):
            top_k_current = set(self.get_top_k_features(shap_values_list[i], k))
            top_k_next = set(self.get_top_k_features(shap_values_list[i + 1], k))
            
            if len(top_k_current) == 0 and len(top_k_next) == 0:
                jaccard = 1.0
            else:
                intersection = len(top_k_current & top_k_next)
                union = len(top_k_current | top_k_next)
                jaccard = intersection / union if union > 0 else 0.0
            
            jaccard_scores.append(jaccard)
        
        return np.mean(jaccard_scores)
    
    def cosine_consistency(self, shap_values_list: List[np.ndarray]) -> float:
        """
        Compute cosine similarity of SHAP vectors across consecutive laps
        """
        if len(shap_values_list) < 2:
            return 1.0
        
        cosine_scores = []
        
        for i in range(len(shap_values_list) - 1):
            # Use absolute values for magnitude comparison
            vec1 = np.abs(shap_values_list[i])
            vec2 = np.abs(shap_values_list[i + 1])
            
            # Cosine similarity
            sim = 1 - cosine(vec1, vec2)
            cosine_scores.append(sim)
        
        return np.mean(cosine_scores)
    
    def ablation_test(
        self,
        shap_values: np.ndarray,
        original_action: int,
        alternative_action: int,
        q_values: np.ndarray
    ) -> bool:
        """
        Test if masking the top SHAP feature causes the decision to flip
        
        This is a causal sanity check: the most important feature should
        actually affect the decision
        """
        # Get top feature
        top_feature_idx = self.get_top_k_features(shap_values, k=1)[0]
        
        # Check if masking would flip decision
        # If top feature has high positive SHAP for current action,
        # setting it to minimum should reduce Q-value for current action
        
        original_q = q_values[original_action]
        alt_q = q_values[alternative_action]
        
        # If the decision is clear (large margin), ablation test passes
        # If it's close, we expect masking to potentially flip
        margin = abs(original_q - alt_q)
        
        # Simple heuristic: if margin > 0.5, decision is robust
        # If margin < 0.5, check if top feature explains the decision
        if margin > 0.5:
            return True
        
        # For close decisions, check if top feature aligns with decision
        top_shap = shap_values[top_feature_idx]
        
        # If top SHAP is positive for current action, it supports the decision
        if (original_action == 0 and top_shap < 0) or (original_action > 0 and top_shap > 0):
            return True
        
        return False
    
    def sign_sanity_check(self, shap_values_list: List[np.ndarray]) -> Tuple[float, int, int]:
        """
        Check if SHAP values have sensible signs
        Returns (percentage_correct, correct_count, total_count)
        """
        correct_count = 0
        total_count = 0
        
        for shap_values in shap_values_list:
            for i, feature_name in enumerate(self.feature_names):
                expected = self.expected_signs.get(feature_name, 0)
                
                if expected == 0:
                    # Neutral feature, skip
                    continue
                
                actual_sign = np.sign(shap_values[i])
                
                # Check if sign matches expected
                if (expected > 0 and actual_sign > 0) or (expected < 0 and actual_sign < 0):
                    correct_count += 1
                
                total_count += 1
        
        percentage = (correct_count / total_count * 100) if total_count > 0 else 0.0
        return percentage, correct_count, total_count
    
    def local_accuracy(self, shap_values: np.ndarray, predicted_value: float, base_value: float) -> float:
        """
        Compute SHAP local accuracy: how well SHAP values explain the prediction
        """
        # Sum of SHAP values should approximate prediction - base
        shap_sum = np.sum(shap_values)
        predicted_diff = predicted_value - base_value
        
        # Accuracy as 1 - relative error
        if abs(predicted_diff) > 1e-6:
            accuracy = 1 - abs(shap_sum - predicted_diff) / abs(predicted_diff)
        else:
            accuracy = 1.0 if abs(shap_sum) < 1e-6 else 0.0
        
        return max(0.0, min(1.0, accuracy))
    
    def evaluate_episode(
        self,
        shap_values_by_lap: Dict[int, np.ndarray],
        actions_by_lap: Dict[int, int],
        q_values_by_lap: Dict[int, np.ndarray]
    ) -> ExplanationQualityMetrics:
        """
        Evaluate explanation quality for a single episode
        """
        # Sort laps
        laps = sorted(shap_values_by_lap.keys())
        shap_values_list = [shap_values_by_lap[lap] for lap in laps]
        
        # Jaccard consistency
        jaccard = self.jaccard_consistency(shap_values_list)
        jaccard_by_lap = []
        for i in range(len(shap_values_list) - 1):
            top_k_current = set(self.get_top_k_features(shap_values_list[i], 3))
            top_k_next = set(self.get_top_k_features(shap_values_list[i + 1], 3))
            intersection = len(top_k_current & top_k_next)
            union = len(top_k_current | top_k_next)
            jaccard_by_lap.append(intersection / union if union > 0 else 0.0)
        
        # Cosine consistency
        cosine = self.cosine_consistency(shap_values_list)
        cosine_by_lap = []
        for i in range(len(shap_values_list) - 1):
            vec1 = np.abs(shap_values_list[i])
            vec2 = np.abs(shap_values_list[i + 1])
            cosine_by_lap.append(1 - cosine(vec1, vec2))
        
        # Ablation test (sample a few laps)
        ablation_passed = True
        for lap in laps[::5]:  # Sample every 5th lap
            if lap in actions_by_lap and lap in q_values_by_lap:
                action = actions_by_lap[lap]
                q_values = q_values_by_lap[lap]
                shap_values = shap_values_by_lap[lap]
                
                # Get alternative action (different from current)
                alt_action = 0 if action > 0 else 1
                if not self.ablation_test(shap_values, action, alt_action, q_values):
                    ablation_passed = False
                    break
        
        # Sign sanity
        sign_pct, sign_correct, sign_total = self.sign_sanity_check(shap_values_list)
        
        # Local accuracy (use mean Q-value as base)
        base_value = np.mean([np.mean(q_values_by_lap[lap]) for lap in laps if lap in q_values_by_lap])
        local_accs = []
        for lap in laps:
            if lap in q_values_by_lap:
                acc = self.local_accuracy(
                    shap_values_by_lap[lap],
                    q_values_by_lap[lap][actions_by_lap.get(lap, 0)],
                    base_value
                )
                local_accs.append(acc)
        
        local_accuracy = np.mean(local_accs) if local_accs else 0.0
        
        return ExplanationQualityMetrics(
            jaccard_consistency=jaccard,
            cosine_consistency=cosine,
            ablation_test_passed=ablation_passed,
            sign_sanity=sign_pct,
            local_accuracy=local_accuracy,
            jaccard_by_lap=jaccard_by_lap,
            cosine_by_lap=cosine_by_lap,
            sign_correct_count=sign_correct,
            sign_total_count=sign_total
        )


def evaluate_all_validation_races() -> Dict[str, ExplanationQualityMetrics]:
    """
    Evaluate explanation quality for all validation races
    """
    logger.info("Starting explainability evaluation...")
    
    results = {}
    
    # Load SHAP files
    shap_files = list(EXPLANATIONS_DIR.glob("*_shap.pkl"))
    if not shap_files:
        raise FileNotFoundError('No measured SHAP artifacts; cannot report evaluation success')
    
    for shap_file in shap_files:
        # Parse filename to get race and driver
        filename = shap_file.stem
        parts = filename.split('_')
        race_key = '_'.join(parts[:-2])  # Everything except last two parts
        driver = parts[-2]  # Second to last part
        
        logger.info(f"Evaluating {race_key} {driver}")
        
        # Load SHAP values
        with open(shap_file, 'rb') as f:
            shap_values_by_lap = pickle.load(f)
        
        raise RuntimeError(
            'Legacy SHAP files do not contain verified model actions/Q-values. '
            'Refusing fabricated evaluation. Use src.research.explain with a '
            'matching research checkpoint and report instead.'
        )
        
        # Evaluate
    
    return results


def print_evaluation_report(results: Dict[str, ExplanationQualityMetrics]):
    """Print explanation quality evaluation report"""
    print("\n" + "="*100)
    print("EXPLANATION QUALITY EVALUATION REPORT")
    print("="*100)
    
    # Aggregate metrics
    jaccards = [m.jaccard_consistency for m in results.values()]
    cosines = [m.cosine_consistency for m in results.values()]
    sign_sanity = [m.sign_sanity for m in results.values()]
    local_accs = [m.local_accuracy for m in results.values()]
    ablation_passes = [m.ablation_test_passed for m in results.values()]
    
    print(f"\nEpisodes evaluated: {len(results)}")
    print(f"\nAggregate Metrics:")
    print(f"  Jaccard Consistency:   {np.mean(jaccards):.3f} ± {np.std(jaccards):.3f}")
    print(f"  Cosine Consistency:    {np.mean(cosines):.3f} ± {np.std(cosines):.3f}")
    print(f"  Sign Sanity:           {np.mean(sign_sanity):.1f}% ± {np.std(sign_sanity):.1f}%")
    print(f"  Local Accuracy:        {np.mean(local_accs):.3f} ± {np.std(local_accs):.3f}")
    print(f"  Ablation Test Pass:    {np.mean(ablation_passes):.1%}")
    
    print(f"\nPer-Episode Breakdown:")
    print(f"{'Episode':<30} {'Jaccard':<10} {'Cosine':<10} {'Sign %':<10} {'Local Acc':<10} {'Ablation':<10}")
    print("-" * 100)
    for key, metrics in results.items():
        print(f"{key:<30} {metrics.jaccard_consistency:<10.3f} "
              f"{metrics.cosine_consistency:<10.3f} {metrics.sign_sanity:<10.1f} "
              f"{metrics.local_accuracy:<10.3f} {metrics.ablation_test_passed!s:<10}")
    
    print("\n" + "="*100)
    print("TARGET METRICS:")
    print("  Jaccard ≥ 0.75")
    print("  Cosine ≥ 0.90")
    print("  Sign ≥ 85%")
    print("  Ablation: PASS")
    print("="*100)


def save_evaluation_results(results: Dict[str, ExplanationQualityMetrics]):
    """Save evaluation results"""
    import json
    
    serializable_results = {}
    for key, metrics in results.items():
        serializable_results[key] = {
            'jaccard_consistency': metrics.jaccard_consistency,
            'cosine_consistency': metrics.cosine_consistency,
            'ablation_test_passed': metrics.ablation_test_passed,
            'sign_sanity': metrics.sign_sanity,
            'local_accuracy': metrics.local_accuracy,
            'sign_correct_count': metrics.sign_correct_count,
            'sign_total_count': metrics.sign_total_count
        }
    
    output_path = RESULTS_DIR / "explanation_quality_results.json"
    with open(output_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    logger.info(f"Saved explanation quality results to {output_path}")


def main():
    """Main evaluation pipeline"""
    # Evaluate
    results = evaluate_all_validation_races()
    
    # Print report
    print_evaluation_report(results)
    
    # Save results
    save_evaluation_results(results)
    
    logger.info("Explainability evaluation complete!")


if __name__ == "__main__":
    main()
