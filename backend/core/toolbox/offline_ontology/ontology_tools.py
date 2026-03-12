from typing import Dict, Any, List, Optional
from ...toolbox.toolbox import Tool, ToolDefinition, ToolParameter
from ...knowledge_base.graph import get_knowledge_graph
from ...knowledge_base.schema import Node, Edge
from .ontology_api import OfflineOntologyManager
import logging

logger = logging.getLogger(__name__)

# Default ontology path
DEFAULT_ONTOLOGY_PATH = "/DATA/OntoBot/ontology/oro.owl"

class FetchNodeFromOntologyTool(Tool):
    """Tool for fetching an entity from an offline ontology OWL file."""
    
    def __init__(self):
        super().__init__(
            name="fetch_node_from_ontology",
            description="Fetch a class or specific individual from a local OWL ontology file and add it to the local graph. " \
            "USEFUL FOR: Integrating static knowledge from offline .owl files (like ORO) into the active knowledge graph."
        )
        self.manager = OfflineOntologyManager(DEFAULT_ONTOLOGY_PATH)
    
    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="uri_or_label",
                    type="string",
                    description="The URI or RDFS Label of the entity to fetch (e.g. 'Table', 'http://knowrob.org/kb/knowrob.owl#Table')"
                ),
                ToolParameter(
                    name="ontology_path",
                    type="string",
                    description=f"Path to the OWL file (default: {DEFAULT_ONTOLOGY_PATH})",
                    required=False,
                    default=DEFAULT_ONTOLOGY_PATH
                )
            ],
            return_type="string",
            return_description="ID of the created entity in the local graph."
        )
    
    async def execute(self, **kwargs) -> str:
        uri_or_label = kwargs.get("uri_or_label")
        ontology_path = kwargs.get("ontology_path", DEFAULT_ONTOLOGY_PATH)
        
        if not uri_or_label:
            raise ValueError("uri_or_label is required")
            
        # Ensure manager has correct path loaded
        if self.manager.ontology_path != ontology_path or not self.manager._loaded:
            if not self.manager.load_ontology(ontology_path):
                raise ValueError(f"Could not load ontology from {ontology_path}")
                
        entity_data = self.manager.get_entity(uri_or_label)
        if not entity_data:
            return f"Entity '{uri_or_label}' not found in ontology."
            
        # Add to local graph
        graph = get_knowledge_graph()
        if not await graph.is_connected():
            await graph.connect()
            
        # Create Node
        # We use the URI as the ID to ensure uniqueness and alignment
        node_id = entity_data['uri']
        
        # Clean up type - usually it's a URI, we might want just the fragment
        node_type = entity_data['type']
        if node_type and '#' in node_type:
            node_type = node_type.split('#')[-1]
        elif not node_type:
             node_type = "OntologyEntity"

        node = Node(
            node_id=node_id,
            node_type=node_type,
            label=entity_data['label'] or node_id.split('#')[-1],
            description=entity_data['description'] or "",
            properties=entity_data['properties']
        )
        # Add source ontology property
        node.properties['source_ontology'] = ontology_path
        
        result_id = await graph.add_entity(node)
        return f"Entity added: {result_id} ({node.label})"

    def format_result(self, result: str) -> str:
        return result


class FetchRelationshipFromOntologyTool(Tool):
    """Tool for fetching relationships from an offline ontology."""
    
    def __init__(self):
        super().__init__(
            name="fetch_relationship_from_ontology",
            description="Fetch outgoing relationships for an entity from a local OWL ontology. " \
            "USEFUL FOR: Exploring properties and connections of an entity in an offline ontology."
        )
        self.manager = OfflineOntologyManager(DEFAULT_ONTOLOGY_PATH)
        
    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="subject_uri_or_label",
                    type="string",
                    description="URI or Label of the subject entity"
                ),
                ToolParameter(
                    name="property_uri",
                    type="string",
                    description="Optional URI of specific property to fetch",
                    required=False
                ),
                ToolParameter(
                    name="ontology_path",
                    type="string",
                    description=f"Path to the OWL file (default: {DEFAULT_ONTOLOGY_PATH})",
                    required=False,
                    default=DEFAULT_ONTOLOGY_PATH
                )
            ],
            return_type="string",
            return_description="Summary of added relationships."
        )

    async def execute(self, **kwargs) -> str:
        # Support aliases
        subject = kwargs.get("subject_uri_or_label") or kwargs.get("subject_id")
        prop = kwargs.get("property_uri") or kwargs.get("property_id")
        ontology_path = kwargs.get("ontology_path", DEFAULT_ONTOLOGY_PATH)
        
        if not subject:
            raise ValueError("subject_uri_or_label (or subject_id) is required")

        if self.manager.ontology_path != ontology_path or not self.manager._loaded:
             if not self.manager.load_ontology(ontology_path):
                raise ValueError(f"Could not load ontology from {ontology_path}")
                
        # First ensure subject exists in graph (fetch if needed)
        # We can reuse FetchNode logic efficiently or just let add_relationship handle it 
        # (but add_relationship usually expects nodes to exist or creates stubs).
        # Better to try to fully fetch the subject first.
        subject_data = self.manager.get_entity(subject)
        if not subject_data:
            return f"Subject '{subject}' not found in ontology."
            
        graph = get_knowledge_graph()
        if not await graph.is_connected():
            await graph.connect()
            
        # Add subject node
        subj_id = subject_data['uri']
        subj_type = subject_data['type'].split('#')[-1] if subject_data['type'] else "OntologyEntity"
        subj_node = Node(
            node_id=subj_id, 
            node_type=subj_type,
            label=subject_data['label'] or subj_id.split('#')[-1],
            description=subject_data['description'] or "",
            properties=subject_data['properties']
        )
        await graph.add_entity(subj_node)
        
        # Get relationships
        rels = self.manager.get_relationships(subject, prop)
        if not rels:
            return f"No relationships found for {subject}"
            
        added_count = 0
        for rel in rels:
            # For each relationship, we might need to add the object node if it's not a literal
            if not rel['is_literal']:
                obj_uri = rel['object_uri']
                # Try to get minimal object info if we don't have it fully derived (get_relationships returns limited info)
                # But creating a node with just ID is often enough, we can fetch details later if needed.
                # However, for better graph, let's minimally add it.
                obj_node = Node(
                    node_id=obj_uri,
                    node_type="OntologyEntity", # Unknown specific type without further query
                    label=rel['object_label'] or obj_uri.split('#')[-1]
                )
                await graph.add_entity(obj_node)
                
                edge = Edge(
                    source_id=subj_id,
                    target_id=obj_uri,
                    relationship_type=rel['property_uri'].split('#')[-1], # Use fragment as type
                    label=rel['property_label'],
                    properties={'uri': rel['property_uri'], 'source': 'offline_ontology'}
                )
                await graph.add_relationship(edge)
                added_count += 1
            else:
                 # It's a literal value. Currently our graph model supports properties on nodes, 
                 # OR we can create a "LiteralNode". 
                 # Let's see how FetchRelationshipTool (Wikidata) does it. 
                 # It creates LiteralNodes. We should mimic that.
                 val = rel['object_value']
                 lit_id = f"{subj_id}_{rel['property_uri']}_{hash(val)}"
                 
                 lit_node = Node(
                     node_id=lit_id,
                     node_type="LiteralValue",
                     label=str(val),
                     description=f"{rel.get('datatype', 'Literal')} value",
                     properties={'value': val, 'datatype': rel.get('datatype')}
                 )
                 await graph.add_entity(lit_node)
                 
                 edge = Edge(
                     source_id=subj_id,
                     target_id=lit_id,
                     relationship_type=rel['property_uri'].split('#')[-1],
                     label=rel['property_label'],
                     properties={'uri': rel['property_uri'], 'source': 'offline_ontology'}
                 )
                 await graph.add_relationship(edge)
                 added_count += 1
                 
        return f"Added {added_count} relationships for {subj_node.label}."

    def format_result(self, result: str) -> str:
        return result


class FetchReverseRelationshipFromOntologyTool(Tool):
    """Tool for fetching incoming relationships from an offline ontology."""
    
    def __init__(self):
        super().__init__(
            name="fetch_reverse_relationship_from_ontology",
            description="Find all entities in an offline ontology that point to a target entity via a specific property. " \
            "USEFUL FOR: Finding 'what is an instance of X' or 'what uses X'."
        )
        self.manager = OfflineOntologyManager(DEFAULT_ONTOLOGY_PATH)
        
    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="object_uri_or_label",
                    type="string",
                    description="URI or Label of the target object entity"
                ),
                ToolParameter(
                    name="property_uri",
                    type="string",
                    description="URI of the property to search for"
                ),
                ToolParameter(
                    name="ontology_path",
                    type="string",
                    description=f"Path to the OWL file (default: {DEFAULT_ONTOLOGY_PATH})",
                    required=False,
                    default=DEFAULT_ONTOLOGY_PATH
                )
            ],
            return_type="string",
            return_description="Summary of found reverse relationships"
        )
        
    async def execute(self, **kwargs) -> str:
        # Support aliases for model robustness
        obj = kwargs.get("object_uri_or_label") or kwargs.get("object_id") or kwargs.get("subject_id")
        prop = kwargs.get("property_uri") or kwargs.get("property_id")
        ontology_path = kwargs.get("ontology_path", DEFAULT_ONTOLOGY_PATH)
        
        if not obj or not prop:
            raise ValueError("object_uri_or_label (or object_id/subject_id) and property_uri (or property_id) are required")

        if self.manager.ontology_path != ontology_path or not self.manager._loaded:
             if not self.manager.load_ontology(ontology_path):
                 raise ValueError(f"Could not load ontology from {ontology_path}")
                 
        graph = get_knowledge_graph()
        if not await graph.is_connected():
            await graph.connect()
            
        # Ensure target object exists/is added
        obj_data = self.manager.get_entity(obj)
        if not obj_data:
            return f"Target object '{obj}' not found in ontology."
            
        obj_id = obj_data['uri']
        obj_type = obj_data['type'].split('#')[-1] if obj_data['type'] else "OntologyEntity"
        obj_node = Node(
            node_id=obj_id,
            node_type=obj_type,
            label=obj_data['label'] or obj_id.split('#')[-1],
            properties=obj_data['properties']
        )
        await graph.add_entity(obj_node)
        
        # Get reverse relationships
        rels = self.manager.get_reverse_relationships(obj, prop)
        if not rels:
            return f"No reverse relationships found for {obj} with property {prop}"
            
        added_count = 0
        for rel in rels:
            subj_uri = rel['subject_uri']
            # Add subject node (minimal)
            subj_node = Node(
                node_id=subj_uri,
                node_type="OntologyEntity",
                label=rel['subject_label'] or subj_uri.split('#')[-1]
            )
            await graph.add_entity(subj_node)
            
            edge = Edge(
                source_id=subj_uri,
                target_id=obj_id,
                relationship_type=rel['property_uri'].split('#')[-1],
                label=rel['property_label'],
                properties={'uri': rel['property_uri'], 'source': 'offline_ontology'}
            )
            await graph.add_relationship(edge)
            added_count += 1
            
        return f"Added {added_count} incoming relationships pointing to {obj_node.label}."

    def format_result(self, result: str) -> str:
        return result
