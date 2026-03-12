"""
Answer Accuracy Evaluation Module.

This module provides comprehensive evaluation metrics for comparing predicted answers
and knowledge graphs against ground truth from LC-QuAD 2.0 dataset.
"""

from typing import Dict, List, Set, Tuple, Optional, Any
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

from .sparql_executor import SPARQLExecutor

logger = logging.getLogger(__name__)


class AnswerAccuracyEvaluator:
    """
    Comprehensive answer accuracy evaluator.
    
    Supports multiple evaluation metrics:
    - Semantic similarity (text-based)
    - Entity IoU (entity overlap)
    - Property IoU (property overlap)
    - Triple Precision/Recall/F1 (triple-level comparison)
    - Graph Edit Distance (structural similarity)
    """
    
    def __init__(self, 
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 sparql_endpoint: str = "https://query.wikidata.org/sparql"):
        """
        Initialize evaluator.
        
        Args:
            embedding_model: Sentence transformer model for semantic similarity
            sparql_endpoint: SPARQL endpoint for ground truth execution
        """
        self.embedding_model_name = embedding_model
        self.embedding_model = None  # Lazy load
        self.sparql_executor = SPARQLExecutor(endpoint=sparql_endpoint)
    
    def _load_embedding_model(self):
        """Lazy load embedding model."""
        if self.embedding_model is None:
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
    
    def semantic_similarity(self, predicted_answer: str, ground_truth_answer: str) -> float:
        """
        Compute semantic similarity between predicted and ground truth answers.
        
        Uses sentence embeddings and cosine similarity.
        
        Args:
            predicted_answer: Predicted answer text
            ground_truth_answer: Ground truth answer text
            
        Returns:
            Cosine similarity score (0-1)
        """
        if not predicted_answer or not ground_truth_answer:
            return 0.0
        
        self._load_embedding_model()
        
        # Compute embeddings
        embeddings = self.embedding_model.encode([predicted_answer, ground_truth_answer])
        
        # Compute cosine similarity
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        
        return float(similarity)
    
    def entity_iou(self, predicted_entities: Set[str], ground_truth_entities: Set[str]) -> float:
        """
        Compute Intersection over Union for entities.
        
        Args:
            predicted_entities: Set of predicted Wikidata entity IDs (Q-numbers)
            ground_truth_entities: Set of ground truth entity IDs
            
        Returns:
            IoU score (0-1)
        """
        if not predicted_entities and not ground_truth_entities:
            return 1.0  # Both empty = perfect match
        
        if not predicted_entities or not ground_truth_entities:
            return 0.0  # One empty, one not = no overlap
        
        intersection = len(predicted_entities & ground_truth_entities)
        union = len(predicted_entities | ground_truth_entities)
        
        return intersection / union if union > 0 else 0.0
    
    def property_iou(self, predicted_properties: Set[str], ground_truth_properties: Set[str]) -> float:
        """
        Compute Intersection over Union for properties.
        
        Args:
            predicted_properties: Set of predicted Wikidata property IDs (P-numbers)
            ground_truth_properties: Set of ground truth property IDs
            
        Returns:
            IoU score (0-1)
        """
        if not predicted_properties and not ground_truth_properties:
            return 1.0
        
        if not predicted_properties or not ground_truth_properties:
            return 0.0
        
        intersection = len(predicted_properties & ground_truth_properties)
        union = len(predicted_properties | ground_truth_properties)
        
        return intersection / union if union > 0 else 0.0
    
    def triple_precision_recall_f1(self, 
                                   predicted_triples: Set[Tuple[str, str, str]], 
                                   ground_truth_triples: Set[Tuple[str, str, str]]) -> Dict[str, float]:
        """
        Compute precision, recall, and F1 score for triples.
        
        Args:
            predicted_triples: Set of predicted (subject, predicate, object) triples
            ground_truth_triples: Set of ground truth triples
            
        Returns:
            Dictionary with 'precision', 'recall', 'f1' scores
        """
        if not predicted_triples and not ground_truth_triples:
            return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
        
        if not predicted_triples:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        if not ground_truth_triples:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        # Calculate metrics
        true_positives = len(predicted_triples & ground_truth_triples)
        
        precision = true_positives / len(predicted_triples) if predicted_triples else 0.0
        recall = true_positives / len(ground_truth_triples) if ground_truth_triples else 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def graph_edit_distance(self, 
                           predicted_graph: nx.Graph, 
                           ground_truth_graph: nx.Graph) -> float:
        """
        Compute normalized Graph Edit Distance.
        
        GED measures the minimum number of edit operations (node/edge insertions,
        deletions, substitutions) needed to transform one graph into another.
        
        Args:
            predicted_graph: Predicted knowledge graph as NetworkX graph
            ground_truth_graph: Ground truth graph
            
        Returns:
            Normalized GED score (0-1, where 0 is identical)
        """
        try:
            # Use NetworkX's graph edit distance (approximation for large graphs)
            ged = nx.graph_edit_distance(predicted_graph, ground_truth_graph, timeout=10)
            
            # Normalize by maximum possible distance
            max_nodes = max(predicted_graph.number_of_nodes(), ground_truth_graph.number_of_nodes())
            max_edges = max(predicted_graph.number_of_edges(), ground_truth_graph.number_of_edges())
            max_distance = max_nodes + max_edges
            
            normalized_ged = ged / max_distance if max_distance > 0 else 0.0
            
            # Return similarity (1 - distance)
            return 1.0 - min(normalized_ged, 1.0)
            
        except Exception as e:
            logger.warning(f"Graph edit distance computation failed: {e}")
            return 0.0
    
    def extract_kg_entities_properties(self, knowledge_graph: Dict) -> Tuple[Set[str], Set[str]]:
        """
        Extract entities and properties from a knowledge graph structure.
        
        Args:
            knowledge_graph: Knowledge graph dictionary with 'nodes' and 'edges'
            
        Returns:
            Tuple of (entities set, properties set)
        """
        entities = set()
        properties = set()
        
        # Extract from nodes
        for node in knowledge_graph.get('nodes', []):
            node_id = node.get('id', '')
            if node_id.startswith('Q'):
                entities.add(node_id)
        
        # Extract from edges
        for edge in knowledge_graph.get('edges', []):
            edge_type = edge.get('type', '')
            if edge_type.startswith('P'):
                properties.add(edge_type)
            
            # Also check source/target for entities
            source = edge.get('source', '')
            target = edge.get('target', '')
            if source.startswith('Q'):
                entities.add(source)
            if target.startswith('Q'):
                entities.add(target)
        
        return entities, properties
    
    def kg_to_triples(self, knowledge_graph: Dict) -> Set[Tuple[str, str, str]]:
        """
        Convert knowledge graph to set of triples.
        
        Args:
            knowledge_graph: Knowledge graph dictionary with 'edges'
            
        Returns:
            Set of (subject, predicate, object) triples
        """
        triples = set()
        
        for edge in knowledge_graph.get('edges', []):
            source = edge.get('source', '')
            edge_type = edge.get('type', '')
            target = edge.get('target', '')
            
            if source and edge_type and target:
                triples.add((source, edge_type, target))
        
        return triples
    
    def kg_to_networkx(self, knowledge_graph: Dict) -> nx.Graph:
        """
        Convert knowledge graph to NetworkX graph.
        
        Args:
            knowledge_graph: Knowledge graph dictionary
            
        Returns:
            NetworkX graph
        """
        G = nx.Graph()
        
        # Add nodes
        for node in knowledge_graph.get('nodes', []):
            node_id = node.get('id', '')
            if node_id:
                G.add_node(node_id, **node)
        
        # Add edges
        for edge in knowledge_graph.get('edges', []):
            source = edge.get('source', '')
            target = edge.get('target', '')
            if source and target:
                G.add_edge(source, target, **edge)
        
        return G
    
    def evaluate(self, 
                 predicted_answer: str,
                 predicted_kg: Dict,
                 ground_truth_sparql: str,
                 ground_truth_answer: Optional[str] = None,
                 metrics_config: Optional[Dict[str, bool]] = None) -> Dict[str, Any]:
        """
        Comprehensive evaluation with all metrics.
        
        Args:
            predicted_answer: Predicted answer text
            predicted_kg: Predicted knowledge graph
            ground_truth_sparql: Ground truth SPARQL query
            ground_truth_answer: Optional ground truth answer text
            metrics_config: Dict specifying which metrics to compute
            
        Returns:
            Dictionary with all computed metrics
        """
        if metrics_config is None:
            metrics_config = {
                'semantic_similarity': True,
                'entity_iou': True,
                'property_iou': True,
                'triple_metrics': True,
                'graph_edit_distance': False  # Expensive, off by default
            }
        
        results = {}
        
        # Extract ground truth entities and properties from SPARQL
        gt_entities = self.sparql_executor.extract_entities_from_sparql(ground_truth_sparql)
        gt_properties = self.sparql_executor.extract_properties_from_sparql(ground_truth_sparql)
        gt_triples = self.sparql_executor.extract_triples_from_sparql(ground_truth_sparql)
        
        # Extract predicted entities and properties from KG
        pred_entities, pred_properties = self.extract_kg_entities_properties(predicted_kg)
        pred_triples = self.kg_to_triples(predicted_kg)
        
        # Compute semantic similarity
        if metrics_config.get('semantic_similarity', True) and ground_truth_answer:
            results['semantic_similarity'] = self.semantic_similarity(
                predicted_answer, ground_truth_answer
            )
        
        # Compute entity IoU
        if metrics_config.get('entity_iou', True):
            results['entity_iou'] = self.entity_iou(pred_entities, gt_entities)
            results['entity_counts'] = {
                'predicted': len(pred_entities),
                'ground_truth': len(gt_entities),
                'intersection': len(pred_entities & gt_entities)
            }
        
        # Compute property IoU
        if metrics_config.get('property_iou', True):
            results['property_iou'] = self.property_iou(pred_properties, gt_properties)
            results['property_counts'] = {
                'predicted': len(pred_properties),
                'ground_truth': len(gt_properties),
                'intersection': len(pred_properties & gt_properties)
            }
        
        # Compute triple metrics
        if metrics_config.get('triple_metrics', True):
            triple_metrics = self.triple_precision_recall_f1(pred_triples, gt_triples)
            results['triple_precision'] = triple_metrics['precision']
            results['triple_recall'] = triple_metrics['recall']
            results['triple_f1'] = triple_metrics['f1']
            results['triple_counts'] = {
                'predicted': len(pred_triples),
                'ground_truth': len(gt_triples),
                'correct': len(pred_triples & gt_triples)
            }
        
        # Compute graph edit distance (optional, expensive)
        if metrics_config.get('graph_edit_distance', False):
            pred_graph = self.kg_to_networkx(predicted_kg)
            # For GED, we need to construct ground truth graph from SPARQL
            # This is complex, so we'll skip for now unless explicitly needed
            results['graph_edit_distance'] = None
        
        return results
