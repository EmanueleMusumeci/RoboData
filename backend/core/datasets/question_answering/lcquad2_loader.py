"""
LC-QuAD 2.0 Dataset Loader for RoboData.

LC-QuAD 2.0 is a dataset for complex question answering over knowledge graphs.
It contains natural language questions with corresponding SPARQL queries for both Wikidata and DBpedia.
"""

from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import logging
import re

from .base_qa import BaseQADataLoader
from ..generic.json_loader import JSONDataLoader

logger = logging.getLogger(__name__)


class LCQuAD2DataLoader(BaseQADataLoader, JSONDataLoader):
    """
    Data loader for the LC-QuAD 2.0 dataset.
    
    LC-QuAD 2.0 is a dataset for question answering over knowledge graphs, 
    containing natural language questions paired with SPARQL queries for both Wikidata and DBpedia.
    
    Expected JSON structure:
    [
        {
            "question": "Natural language question",
            "paraphrased_question": "Alternative phrasing",
            "sparql_wikidata": "SPARQL query for Wikidata",
            "sparql_dbpedia18": "SPARQL query for DBpedia",
            "uid": "Unique question ID",
            "template": "Template pattern",
            "template_id": "Template ID",
            "answer": [...],  # List of answers
            "subgraph": "Subgraph type",
            ...
        },
        ...
    ]
    """
    
    def __init__(self, data_path: Union[str, Path], target_kb: str = "wikidata", **kwargs):
        """
        Initialize LC-QuAD 2.0 data loader.
        
        Args:
            data_path: Path to the LC-QuAD 2.0 JSON file
            target_kb: Target knowledge base ('wikidata' or 'dbpedia')
            **kwargs: Additional parameters
        """
        self.target_kb = target_kb.lower()
        if self.target_kb not in ["wikidata", "dbpedia"]:
            logger.warning(f"Unknown target KB '{target_kb}', defaulting to 'wikidata'")
            self.target_kb = "wikidata"
        
        JSONDataLoader.__init__(self, data_path, **kwargs)
        self._analyze_dataset()
    
    def _analyze_dataset(self) -> None:
        """Analyze the loaded dataset and extract metadata."""
        if not self._data:
            return
        
        # Count questions by various criteria
        question_lengths = []
        sparql_lengths = []
        template_counts = {}
        subgraph_counts = {}
        questions_with_answers = 0
        
        for item in self._data:
            # Question analysis
            question = item.get('question') or ''
            question_lengths.append(len(question.split()))
            
            # SPARQL analysis
            sparql_key = 'sparql_wikidata' if self.target_kb == 'wikidata' else 'sparql_dbpedia18'
            sparql = item.get(sparql_key) or ''
            sparql_lengths.append(len(sparql.split()))
            
            # Template analysis
            template = item.get('template', 'unknown')
            if isinstance(template, list):
                template = tuple(template)
            template_counts[template] = template_counts.get(template, 0) + 1
            
            # Subgraph analysis
            subgraph = item.get('subgraph', 'unknown')
            if isinstance(subgraph, list):
                subgraph = tuple(subgraph)
            subgraph_counts[subgraph] = subgraph_counts.get(subgraph, 0) + 1
            
            # Answer analysis
            answers = item.get('answer', [])
            if answers and len(answers) > 0:
                questions_with_answers += 1
        
        # Update metadata with analysis
        self.metadata.update({
            'dataset_type': 'LC-QuAD 2.0',
            'target_kb': self.target_kb,
            'avg_question_length': sum(question_lengths) / len(question_lengths) if question_lengths else 0,
            'avg_sparql_length': sum(sparql_lengths) / len(sparql_lengths) if sparql_lengths else 0,
            'template_distribution': template_counts,
            'total_templates': len(template_counts),
            'subgraph_distribution': subgraph_counts,
            'questions_with_answers': questions_with_answers,
            'answer_coverage': questions_with_answers / len(self._data) if self._data else 0
        })
        
        logger.info(f"LC-QuAD 2.0 dataset analysis complete: {len(self._data)} questions, "
                   f"{len(template_counts)} templates, target KB: {self.target_kb}")
    
    def get_question(self, index: int) -> str:
        """Get the natural language question at the given index."""
        item = self[index]
        return item.get('question', '')
    
    def get_paraphrased_question(self, index: int) -> str:
        """Get the paraphrased question at the given index."""
        item = self[index]
        return item.get('paraphrased_question', '')
    
    def get_answer(self, index: int) -> List[Any]:
        """Get the expected answers at the given index."""
        item = self[index]
        answers = item.get('answer', [])
        return answers if isinstance(answers, list) else []
    
    def get_sparql_query(self, index: int, kb: Optional[str] = None) -> str:
        """
        Get the SPARQL query at the given index.
        
        Args:
            index: Index of the question
            kb: Knowledge base ('wikidata' or 'dbpedia'). If None, uses target_kb.
        
        Returns:
            SPARQL query string
        """
        item = self[index]
        kb = kb or self.target_kb
        
        if kb.lower() == 'wikidata':
            return item.get('sparql_wikidata', '')
        else:
            return item.get('sparql_dbpedia18', '')
    
    def get_template(self, index: int) -> Optional[str]:
        """Get the template pattern for the question at the given index."""
        item = self[index]
        return item.get('template')
    
    def get_template_id(self, index: int) -> Optional[int]:
        """Get the template ID for the question at the given index."""
        item = self[index]
        return item.get('template_id')
    
    def get_subgraph(self, index: int) -> Optional[str]:
        """Get the subgraph type for the question at the given index."""
        item = self[index]
        return item.get('subgraph')
    
    def get_uid(self, index: int) -> Optional[int]:
        """Get the unique ID for the question at the given index."""
        item = self[index]
        return item.get('uid')
    
    def filter_by_template(self, template: str) -> List[Dict[str, Any]]:
        """
        Filter questions by template pattern.
        
        Args:
            template: Template pattern to filter by
            
        Returns:
            List of questions matching the template
        """
        return [item for item in self._data if item.get('template') == template]
    
    def filter_by_subgraph(self, subgraph: str) -> List[Dict[str, Any]]:
        """
        Filter questions by subgraph type.
        
        Args:
            subgraph: Subgraph type to filter by
            
        Returns:
            List of questions matching the subgraph type
        """
        return [item for item in self._data if item.get('subgraph') == subgraph]
    
    def filter_by_has_answer(self, has_answer: bool = True) -> List[Dict[str, Any]]:
        """
        Filter questions by whether they have answers.
        
        Args:
            has_answer: If True, return questions with answers; if False, without answers
            
        Returns:
            List of questions matching the criteria
        """
        filtered = []
        for item in self._data:
            answers = item.get('answer', [])
            has_ans = answers and len(answers) > 0
            if has_ans == has_answer:
                filtered.append(item)
        return filtered
    
    def get_sample(self, n: int = 10, template: Optional[str] = None, 
                   subgraph: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get a sample of questions from the dataset.
        
        Args:
            n: Number of samples to return
            template: Optional template to filter by
            subgraph: Optional subgraph type to filter by
            
        Returns:
            List of sample questions
        """
        data = self._data
        
        if template:
            data = [item for item in data if item.get('template') == template]
        
        if subgraph:
            data = [item for item in data if item.get('subgraph') == subgraph]
        
        # Return first n items (or all if fewer than n)
        return data[:min(n, len(data))]
    
    def extract_wikidata_entities(self, sparql_query: str) -> List[str]:
        """
        Extract Wikidata entity IDs (Q-numbers) from a SPARQL query.
        
        Args:
            sparql_query: The SPARQL query string
            
        Returns:
            List of Wikidata entity IDs found in the query
        """
        # Pattern to match Wikidata entity IDs (Q followed by digits)
        pattern = r'wd:Q\d+'
        matches = re.findall(pattern, sparql_query)
        
        # Remove the 'wd:' prefix to get clean Q-numbers
        entities = [match.replace('wd:', '') for match in matches]
        
        return list(set(entities))  # Remove duplicates
    
    def extract_wikidata_properties(self, sparql_query: str) -> List[str]:
        """
        Extract Wikidata property IDs (P-numbers) from a SPARQL query.
        
        Args:
            sparql_query: The SPARQL query string
            
        Returns:
            List of Wikidata property IDs found in the query
        """
        # Pattern to match Wikidata property IDs (P followed by digits)
        pattern = r'wdt?:P\d+'
        matches = re.findall(pattern, sparql_query)
        
        # Remove prefixes to get clean P-numbers
        properties = []
        for match in matches:
            if match.startswith('wdt:'):
                properties.append(match.replace('wdt:', ''))
            elif match.startswith('wd:'):
                properties.append(match.replace('wd:', ''))
        
        return list(set(properties))  # Remove duplicates
    
    def get_wikidata_analysis(self, index: int) -> Dict[str, Any]:
        """
        Get Wikidata-specific analysis for a question.
        
        Args:
            index: Index of the question
            
        Returns:
            Dictionary with Wikidata entity and property analysis
        """
        item = self[index]
        sparql = self.get_sparql_query(index, kb='wikidata')
        
        entities = self.extract_wikidata_entities(sparql)
        properties = self.extract_wikidata_properties(sparql)
        
        return {
            'question': item.get('question', ''),
            'paraphrased_question': item.get('paraphrased_question', ''),
            'sparql_query': sparql,
            'wikidata_entities': entities,
            'wikidata_properties': properties,
            'entity_count': len(entities),
            'property_count': len(properties),
            'template': item.get('template'),
            'template_id': item.get('template_id'),
            'subgraph': item.get('subgraph'),
            'answer': item.get('answer', [])
        }
    
    def export_for_evaluation(self, output_path: Union[str, Path], 
                            include_wikidata_analysis: bool = True) -> None:
        """
        Export the dataset in a format suitable for evaluation.
        
        Args:
            output_path: Path to save the exported dataset
            include_wikidata_analysis: Whether to include Wikidata entity/property analysis
        """
        import json
        
        output_path = Path(output_path)
        
        export_data = []
        for i in range(len(self._data)):
            item = self[i].copy()
            
            if include_wikidata_analysis:
                wikidata_info = self.get_wikidata_analysis(i)
                item.update({
                    'wikidata_entities': wikidata_info['wikidata_entities'],
                    'wikidata_properties': wikidata_info['wikidata_properties'],
                    'wikidata_entity_count': wikidata_info['entity_count'],
                    'wikidata_property_count': wikidata_info['property_count']
                })
            
            export_data.append(item)
        
        # Save as JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Exported {len(export_data)} LC-QuAD 2.0 questions to {output_path}")
    
    def get_complexity_score(self, index: int) -> Dict[str, Any]:
        """
        Calculate complexity score for a question.
        
        Args:
            index: Index of the question
            
        Returns:
            Dictionary with complexity metrics
        """
        item = self[index]
        sparql = self.get_sparql_query(index)
        
        # Count entities and properties
        entities = self.extract_wikidata_entities(sparql)
        properties = self.extract_wikidata_properties(sparql)
        
        # Question length
        question = item.get('question', '')
        question_length = len(question.split())
        
        # SPARQL length
        sparql_length = len(sparql.split())
        
        # Subgraph complexity mapping
        subgraph_complexity = {
            'center': 1,
            'simple question left': 2,
            'simple question right': 2,
            'left-subgraph': 3,
            'right-subgraph': 3,
            'statement_property': 4,
            'two intentions right subgraph': 5,
            'rank': 4,
            'boolean with filter': 3,
            'string matching simple contains word': 3,
            'string matching type + relation contains word': 4,
        }
        
        subgraph = item.get('subgraph', 'unknown')
        subgraph_score = subgraph_complexity.get(subgraph, 3)
        
        # Overall complexity score (weighted average)
        complexity = (
            len(entities) * 2 +  # Entities are important
            len(properties) * 1.5 +  # Properties matter
            subgraph_score * 2 +  # Subgraph type is significant
            (question_length / 10) +  # Normalize question length
            (sparql_length / 20)  # Normalize SPARQL length
        ) / 10  # Normalize to 0-10 range
        
        return {
            'complexity_score': min(complexity, 10.0),
            'entity_count': len(entities),
            'property_count': len(properties),
            'question_length': question_length,
            'sparql_length': sparql_length,
            'subgraph_type': subgraph,
            'subgraph_score': subgraph_score
        }
    
    def filter_by_complexity(self, 
                           min_entities: Optional[int] = None,
                           max_entities: Optional[int] = None,
                           min_properties: Optional[int] = None,
                           max_properties: Optional[int] = None) -> List[int]:
        """
        Filter questions by SPARQL complexity metrics.
        
        Args:
            min_entities: Minimum number of entities
            max_entities: Maximum number of entities
            min_properties: Minimum number of properties
            max_properties: Maximum number of properties
            
        Returns:
            List of indices matching the criteria
        """
        matching_indices = []
        
        for i in range(len(self._data)):
            sparql = self.get_sparql_query(i)
            entities = self.extract_wikidata_entities(sparql)
            properties = self.extract_wikidata_properties(sparql)
            
            entity_count = len(entities)
            property_count = len(properties)
            
            # Check filters
            if min_entities is not None and entity_count < min_entities:
                continue
            if max_entities is not None and entity_count > max_entities:
                continue
            if min_properties is not None and property_count < min_properties:
                continue
            if max_properties is not None and property_count > max_properties:
                continue
            
            matching_indices.append(i)
        
        return matching_indices
    
    def filter_by_question_length(self,
                                 min_length: Optional[int] = None,
                                 max_length: Optional[int] = None) -> List[int]:
        """
        Filter questions by question length in words.
        
        Args:
            min_length: Minimum question length
            max_length: Maximum question length
            
        Returns:
            List of indices matching the criteria
        """
        matching_indices = []
        
        for i in range(len(self._data)):
            question = self.get_question(i)
            length = len(question.split())
            
            if min_length is not None and length < min_length:
                continue
            if max_length is not None and length > max_length:
                continue
            
            matching_indices.append(i)
        
        return matching_indices
    
    def sample_random(self,
                     n: int,
                     seed: Optional[int] = None,
                     min_entities: Optional[int] = None,
                     max_entities: Optional[int] = None,
                     min_properties: Optional[int] = None,
                     max_properties: Optional[int] = None,
                     min_question_length: Optional[int] = None,
                     max_question_length: Optional[int] = None,
                     subgraph_types: Optional[List[str]] = None,
                     template_ids: Optional[List[str]] = None,
                     has_answer: Optional[bool] = None) -> List[Dict[str, Any]]:
        """
        Random sampling with optional difficulty filters.
        
        Args:
            n: Number of samples to return
            seed: Random seed for reproducibility
            min_entities: Minimum number of entities in SPARQL
            max_entities: Maximum number of entities in SPARQL
            min_properties: Minimum number of properties in SPARQL
            max_properties: Maximum number of properties in SPARQL
            min_question_length: Minimum question length in words
            max_question_length: Maximum question length in words
            subgraph_types: List of subgraph types to include
            template_ids: List of template IDs to include
            has_answer: Filter by whether question has answers
            
        Returns:
            List of sampled questions
        """
        import random
        
        # Set random seed if provided
        if seed is not None:
            random.seed(seed)
        
        # Start with all indices
        candidate_indices = list(range(len(self._data)))
        
        # Apply complexity filters
        if any([min_entities, max_entities, min_properties, max_properties]):
            complexity_indices = self.filter_by_complexity(
                min_entities=min_entities,
                max_entities=max_entities,
                min_properties=min_properties,
                max_properties=max_properties
            )
            candidate_indices = [i for i in candidate_indices if i in complexity_indices]
        
        # Apply question length filter
        if min_question_length or max_question_length:
            length_indices = self.filter_by_question_length(
                min_length=min_question_length,
                max_length=max_question_length
            )
            candidate_indices = [i for i in candidate_indices if i in length_indices]
        
        # Apply subgraph type filter
        if subgraph_types:
            candidate_indices = [
                i for i in candidate_indices
                if self._data[i].get('subgraph') in subgraph_types
            ]
        
        # Apply template ID filter
        if template_ids:
            candidate_indices = [
                i for i in candidate_indices
                if str(self._data[i].get('template_id')) in [str(tid) for tid in template_ids]
            ]
        
        # Apply has_answer filter
        if has_answer is not None:
            candidate_indices = [
                i for i in candidate_indices
                if (len(self._data[i].get('answer', [])) > 0) == has_answer
            ]
        
        # Sample randomly
        sample_size = min(n, len(candidate_indices))
        sampled_indices = random.sample(candidate_indices, sample_size)
        
        # Return sampled items
        sampled_items = [self._data[i] for i in sampled_indices]
        
        logger.info(f"Sampled {len(sampled_items)} questions from {len(candidate_indices)} candidates "
                   f"(filters applied: {len(self._data) - len(candidate_indices)} excluded)")
        
        return sampled_items
    
    def get_complexity_distribution(self) -> Dict[str, Any]:
        """
        Analyze complexity distribution across the dataset.
        
        Returns:
            Dictionary with complexity statistics
        """
        entity_counts = []
        property_counts = []
        complexity_scores = []
        
        for i in range(len(self._data)):
            complexity = self.get_complexity_score(i)
            entity_counts.append(complexity['entity_count'])
            property_counts.append(complexity['property_count'])
            complexity_scores.append(complexity['complexity_score'])
        
        import statistics
        
        return {
            'entity_stats': {
                'min': min(entity_counts) if entity_counts else 0,
                'max': max(entity_counts) if entity_counts else 0,
                'mean': statistics.mean(entity_counts) if entity_counts else 0,
                'median': statistics.median(entity_counts) if entity_counts else 0
            },
            'property_stats': {
                'min': min(property_counts) if property_counts else 0,
                'max': max(property_counts) if property_counts else 0,
                'mean': statistics.mean(property_counts) if property_counts else 0,
                'median': statistics.median(property_counts) if property_counts else 0
            },
            'complexity_stats': {
                'min': min(complexity_scores) if complexity_scores else 0,
                'max': max(complexity_scores) if complexity_scores else 0,
                'mean': statistics.mean(complexity_scores) if complexity_scores else 0,
                'median': statistics.median(complexity_scores) if complexity_scores else 0
            },
            'subgraph_distribution': self.metadata.get('subgraph_distribution', {}),
            'template_distribution': self.metadata.get('template_distribution', {})
        }


# Factory function for creating LC-QuAD 2.0 loader
def create_lcquad2_loader(data_path: Union[str, Path], target_kb: str = "wikidata") -> LCQuAD2DataLoader:
    """
    Factory function to create an LC-QuAD 2.0 data loader.
    
    Args:
        data_path: Path to the LC-QuAD 2.0 dataset file
        target_kb: Target knowledge base ('wikidata' or 'dbpedia')
        
    Returns:
        Initialized LCQuAD2DataLoader instance
    """
    return LCQuAD2DataLoader(data_path, target_kb=target_kb)

