"""
SPARQL Executor for Ground Truth Evaluation.

This module provides utilities for executing SPARQL queries against Wikidata
and extracting entities/properties from SPARQL query strings.
"""

from typing import List, Dict, Set, Optional
import re
import logging
from SPARQLWrapper import SPARQLWrapper, JSON
import time

logger = logging.getLogger(__name__)


class SPARQLExecutor:
    """Execute SPARQL queries and extract entities/properties."""
    
    def __init__(self, endpoint: str = "https://query.wikidata.org/sparql", 
                 user_agent: str = "RoboData/1.0"):
        """
        Initialize SPARQL executor.
        
        Args:
            endpoint: SPARQL endpoint URL
            user_agent: User agent string for requests
        """
        self.endpoint = endpoint
        self.sparql = SPARQLWrapper(endpoint)
        self.sparql.setReturnFormat(JSON)
        self.sparql.addCustomHttpHeader("User-Agent", user_agent)
        self.request_delay = 1.0  # Delay between requests to be respectful
        self.last_request_time = 0
    
    def execute_query(self, sparql_query: str, timeout: int = 30) -> Optional[List[Dict]]:
        """
        Execute a SPARQL query and return results.
        
        Args:
            sparql_query: SPARQL query string
            timeout: Query timeout in seconds
            
        Returns:
            List of result bindings, or None if query fails
        """
        try:
            # Rate limiting
            elapsed = time.time() - self.last_request_time
            if elapsed < self.request_delay:
                time.sleep(self.request_delay - elapsed)
            
            self.sparql.setQuery(sparql_query)
            self.sparql.setTimeout(timeout)
            
            self.last_request_time = time.time()
            results = self.sparql.query().convert()
            
            if "results" in results and "bindings" in results["results"]:
                return results["results"]["bindings"]
            
            return []
            
        except Exception as e:
            logger.error(f"SPARQL query execution failed: {e}")
            logger.debug(f"Query: {sparql_query}")
            return None
    
    def extract_entities_from_sparql(self, sparql_query: str) -> Set[str]:
        """
        Extract Wikidata entity IDs (Q-numbers) from a SPARQL query string.
        
        Args:
            sparql_query: SPARQL query string
            
        Returns:
            Set of Wikidata entity IDs (e.g., {'Q42', 'Q123'})
        """
        # Pattern to match Wikidata entity IDs
        # Matches: wd:Q123, <http://wikidata.dbpedia.org/resource/Q123>, etc.
        patterns = [
            r'wd:Q\d+',  # Standard Wikidata prefix
            r'<http://wikidata\.dbpedia\.org/resource/Q\d+>',  # DBpedia format
            r'<http://www\.wikidata\.org/entity/Q\d+>',  # Full Wikidata URI
        ]
        
        entities = set()
        for pattern in patterns:
            matches = re.findall(pattern, sparql_query)
            for match in matches:
                # Extract just the Q-number
                q_match = re.search(r'Q\d+', match)
                if q_match:
                    entities.add(q_match.group())
        
        return entities
    
    def extract_properties_from_sparql(self, sparql_query: str) -> Set[str]:
        """
        Extract Wikidata property IDs (P-numbers) from a SPARQL query string.
        
        Args:
            sparql_query: SPARQL query string
            
        Returns:
            Set of Wikidata property IDs (e.g., {'P31', 'P279'})
        """
        # Pattern to match Wikidata property IDs
        # Matches: wdt:P31, p:P31, ps:P31, pq:P31, <http://...P31>, etc.
        patterns = [
            r'wdt?:P\d+',  # Standard property prefixes
            r'p:P\d+',  # Property statement
            r'ps:P\d+',  # Property statement value
            r'pq:P\d+',  # Property qualifier
            r'<http://www\.wikidata\.org/entity/P\d+>',  # Full URI
            r'<http://www\.wikidata\.org/prop/[^>]*P\d+>',  # Property paths
        ]
        
        properties = set()
        for pattern in patterns:
            matches = re.findall(pattern, sparql_query)
            for match in matches:
                # Extract just the P-number
                p_match = re.search(r'P\d+', match)
                if p_match:
                    properties.add(p_match.group())
        
        return properties
    
    def extract_triples_from_sparql(self, sparql_query: str) -> Set[tuple]:
        """
        Extract triples (subject, predicate, object) from SPARQL query.
        
        This is a simplified extraction that looks for basic triple patterns.
        More complex SPARQL queries may not be fully captured.
        
        Args:
            sparql_query: SPARQL query string
            
        Returns:
            Set of (subject, predicate, object) tuples
        """
        triples = set()
        
        # Pattern to match basic triple patterns: ?var wdt:P123 wd:Q456
        # Reordered to prioritize specific patterns (wd:Q...) over generic words (\w+)
        triple_pattern = r'(wd:Q\d+|\??\w+)\s+(wdt?:P\d+|p:P\d+|ps:P\d+)\s+(wd:Q\d+|\??\w+)'
        
        matches = re.findall(triple_pattern, sparql_query)
        for match in matches:
            subject, predicate, obj = match
            # Normalize to just IDs
            subject = re.search(r'Q\d+', subject).group() if 'Q' in subject else subject
            predicate = re.search(r'P\d+', predicate).group() if 'P' in predicate else predicate
            obj = re.search(r'Q\d+', obj).group() if 'Q' in obj else obj
            
            triples.add((subject, predicate, obj))
        
        return triples
    
    def get_entity_label(self, entity_id: str, language: str = "en") -> Optional[str]:
        """
        Get the label for a Wikidata entity.
        
        Args:
            entity_id: Wikidata entity ID (e.g., 'Q42')
            language: Language code for label
            
        Returns:
            Entity label or None if not found
        """
        query = f"""
        SELECT ?label WHERE {{
          wd:{entity_id} rdfs:label ?label .
          FILTER(LANG(?label) = "{language}")
        }}
        LIMIT 1
        """
        
        results = self.execute_query(query)
        if results and len(results) > 0:
            return results[0].get("label", {}).get("value")
        
        return None
