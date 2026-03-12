import logging
import rdflib
from rdflib import Graph, URIRef, Literal
from rdflib.namespace import RDF, RDFS, OWL
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)

class OfflineOntologyManager:
    """Wrapper around rdflib to interact with offline OWL ontologies."""
    
    def __init__(self, ontology_path: Optional[str] = None):
        """
        Initialize the offline ontology manager.
        
        Args:
            ontology_path: Path to the OWL file.
        """
        self.graph = Graph()
        self.ontology_path = ontology_path
        self._loaded = False
        
    def load_ontology(self, path: Optional[str] = None) -> bool:
        """
        Load ontology from file.
        
        Args:
            path: Path to OWL file (overrides init path)
            
        Returns:
            True if loaded successfully, False otherwise
        """
        target_path = path or self.ontology_path
        if not target_path:
            logger.error("No ontology path provided")
            return False
            
        try:
            format_hint = 'xml' # Default for .owl files usually
            if target_path.endswith('.ttl'):
                format_hint = 'turtle'
            elif target_path.endswith('.nt'):
                format_hint = 'nt'
                
            logger.info(f"Loading ontology from {target_path}...")
            self.graph.parse(target_path, format=format_hint)
            self.ontology_path = target_path
            self._loaded = True
            logger.info(f"Successfully loaded ontology with {len(self.graph)} triples")
            return True
        except Exception as e:
            logger.error(f"Failed to load ontology from {target_path}: {e}")
            return False
            
    def _ensure_loaded(self) -> bool:
        """Ensure ontology is loaded."""
        if self._loaded:
            return True
        if self.ontology_path:
            return self.load_ontology()
        return False
        
    def get_entity(self, uri_or_label: str) -> Optional[Dict[str, Any]]:
        """
        Get entity details by URI or Label.
        
        Args:
            uri_or_label: Full URI or RDFS label of the entity
            
        Returns:
            Dictionary with entity details or None if not found
        """
        if not self._ensure_loaded():
            return None
            
        # Determine if input is a URI
        if uri_or_label.startswith('http://') or uri_or_label.startswith('https://'):
            subject_uri = URIRef(uri_or_label)
            if (subject_uri, None, None) not in self.graph:
                logger.warning(f"Entity URI {uri_or_label} not found in ontology")
                return None
        else:
            # Search by Label
            found_uri = None
            # SPARQL query for case-insensitive label match could be expensive, 
            # so we iterate or use exact match first.
            # Try exact match first
            for s, p, o in self.graph.triples((None, RDFS.label, Literal(uri_or_label))):
                found_uri = s
                break
                
            if not found_uri:
                # Try simple variations or iterate all labels (slower but safer)
                # For now fail if exact match not found
                logger.warning(f"Entity with label '{uri_or_label}' not found")
                return None
            subject_uri = found_uri
            
        # Extract properties
        entity_data = {
            'uri': str(subject_uri),
            'label': str(self.graph.value(subject_uri, RDFS.label)) if self.graph.value(subject_uri, RDFS.label) else None,
            'description': str(self.graph.value(subject_uri, RDFS.comment)) if self.graph.value(subject_uri, RDFS.comment) else None,
            'type': str(self.graph.value(subject_uri, RDF.type)) if self.graph.value(subject_uri, RDF.type) else None,
            'properties': {}
        }
        
        # Get all properties (excluding label, comment, type which we already got)
        for p, o in self.graph.predicate_objects(subject_uri):
            if p in [RDF.type, RDFS.label, RDFS.comment]:
                continue
            prop_uri = str(p)
            # Try to get readable label for property
            prop_label = str(self.graph.value(p, RDFS.label)) if self.graph.value(p, RDFS.label) else prop_uri.split('/')[-1].split('#')[-1]
            
            if isinstance(o, Literal):
                entity_data['properties'][prop_label] = str(o)
            elif isinstance(o, URIRef):
                # For object properties, store URI
                entity_data['properties'][prop_label] = str(o)
                
        return entity_data

    def get_relationships(self, subject_uri_or_label: str, property_uri: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get all outgoing relationships for a subject.
        
        Args:
            subject_uri_or_label: URI or Label of subject
            property_uri: Optional filter by specific property URI
            
        Returns:
            List of relationship dictionaries
        """
        entity = self.get_entity(subject_uri_or_label)
        if not entity:
            return []
            
        subject_uri = URIRef(entity['uri'])
        predicate_filter = URIRef(property_uri) if property_uri else None
        
        relationships = []
        
        for p, o in self.graph.predicate_objects(subject_uri):
            if predicate_filter and p != predicate_filter:
                continue
                
            # Skip non-relational props if we are looking for generic relationships? 
            # Actually we want all RDF triples potentially.
            # But usually 'relationships' implies ObjectProperties. 
            # Let's return everything for now, can filter in Tool.
            
            prop_label = str(self.graph.value(p, RDFS.label)) if self.graph.value(p, RDFS.label) else str(p).split('/')[-1].split('#')[-1]
            
            rel_data = {
                'property_uri': str(p),
                'property_label': prop_label,
                'subject_uri': entity['uri'],
                'subject_label': entity['label']
            }
            
            if isinstance(o, URIRef):
                obj_label = str(self.graph.value(o, RDFS.label)) if self.graph.value(o, RDFS.label) else None
                rel_data.update({
                    'object_uri': str(o),
                    'object_label': obj_label,
                    'is_literal': False
                })
            else:
                rel_data.update({
                    'object_value': str(o),
                    'is_literal': True,
                    'datatype': str(o.datatype) if hasattr(o, 'datatype') else None
                })
                
            relationships.append(rel_data)
            
        return relationships

    def get_reverse_relationships(self, object_uri_or_label: str, property_uri: str) -> List[Dict[str, Any]]:
        """
        Get all incoming relationships (subject -> property -> object).
        """
        entity = self.get_entity(object_uri_or_label)
        if not entity:
            return []
            
        object_ref = URIRef(entity['uri'])
        predicate = URIRef(property_uri)
        
        relationships = []
        
        for s in self.graph.subjects(predicate, object_ref):
            subj_label = str(self.graph.value(s, RDFS.label)) if self.graph.value(s, RDFS.label) else None
             # Try to get readable label for property
            prop_label = str(self.graph.value(predicate, RDFS.label)) if self.graph.value(predicate, RDFS.label) else property_uri.split('/')[-1].split('#')[-1]

            relationships.append({
                'subject_uri': str(s),
                'subject_label': subj_label,
                'property_uri': property_uri,
                'property_label': prop_label,
                'object_uri': entity['uri'],
                'object_label': entity['label']
            })
            
        return relationships

# Singleton instance to be used if needed, though Tools will likely instantiate their own or share one.
offline_ontology_manager = OfflineOntologyManager()
