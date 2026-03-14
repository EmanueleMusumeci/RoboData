from typing import Dict, Any, List, Optional, Tuple
import requests
import asyncio
import traceback
from ..toolbox import Tool, ToolDefinition, ToolParameter
from .datamodel import WikidataEntity, WikidataProperty, SearchResult, WikidataStatement, convert_api_entity_to_model, convert_api_property_to_model, convert_api_search_to_model
from .wikidata_api import wikidata_api
from .utils import order_properties_by_degree

# Common qualifiers map for better readability
COMMON_QUALIFIERS = {
    "P580": "start time",
    "P582": "end time",
    "P585": "point in time",
    "P1013": "criterion used",
    "P459": "determination method",
    "P248": "stated in",
    "P813": "retrieved",
    "P577": "publication date",
    "P112": "founded by",
    "P17": "country",
    "P131": "located in",
    "P276": "location",
    "P155": "follows",
    "P156": "followed by",
    "P1012": "including",
    "P1011": "excluding",
    "P2241": "reason for deprecation",
    "P4656": "import source",
}

def _format_qualifiers(stmt) -> str:
    """Format all qualifiers for a statement into a readable string."""
    if not stmt.qualifiers:
        return ""
    
    qualifier_parts = []
    
    # Process all qualifiers
    for q_id, q_values in stmt.qualifiers.items():
        # Get readable label if available
        q_label = COMMON_QUALIFIERS.get(q_id, q_id)
        
        # Process values
        q_val_strs = []
        for q_val in q_values:
            if isinstance(q_val, dict) and "time" in q_val:
                q_val_strs.append(str(q_val['time']))
            elif isinstance(q_val, dict) and "amount" in q_val:
                q_val_strs.append(f"{q_val['amount']} {q_val.get('unit', '')}")
            else:
                q_val_strs.append(str(q_val))
        
        if q_val_strs:
            qualifier_parts.append(f"{q_label}: {', '.join(q_val_strs)}")
            
    if not qualifier_parts:
        return ""
        
    return f" [{'; '.join(qualifier_parts)}]"

class GetEntityDataTool(Tool):
    """Tool for getting raw structured data about a Wikidata entity."""
    
    def __init__(self):
        super().__init__(
            name="get_entity_data",
            description="Retrieve raw structured data (JSON dictionary) about a Wikidata entity. Best for programmatically processing data."
        )
    
    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="entity_id",
                    type="string",
                    description="Wikidata entity ID (e.g., Q42)"
                )
            ],
            return_type="object",
            return_description="Raw dictionary containing entity data including labels, descriptions, aliases, and claims."
        )
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Get raw entity data."""
        entity_id = kwargs.get("entity_id")
        if not entity_id:
            raise ValueError("entity_id is required")
        
        try:
            # We use the internal API wrapper directly to get the raw dict
            # CodeAct expects the raw structure with 'claims', 'mainsnak', etc.
            # but wikidata_api.get_entity() processes it and renames 'claims' to 'statements'.
            # We must access the underlying client to get the raw data.
            await wikidata_api.wikidata_throttler.throttle()
            loop = asyncio.get_event_loop()
            entity = await loop.run_in_executor(None, wikidata_api.client.get, entity_id, True)
            await wikidata_api.wikidata_throttler.throttle()
            loop = asyncio.get_event_loop()
            entity = await loop.run_in_executor(None, wikidata_api.client.get, entity_id, True)
            return entity.data
        except Exception as e:
            return {"error": str(e)}

    def format_result(self, result: Dict[str, Any]) -> str:
        """Just return the string representation of the dict for inspection."""
        import json
        return json.dumps(result, default=str)

class GetEntityInfoTool(Tool):
    """Tool for getting comprehensive information about a Wikidata entity, including properties."""
    
    def __init__(self):
        super().__init__(
            name="get_entity_info",
            description="Retrieve comprehensive details about a specific Wikidata entity, including its label, description, and key-value properties/relationships."
        )
        self.entity_limits = {}
        self.initial_limit = 20
        self.increment = 10
    
    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="entity_id",
                    type="string",
                    description="Wikidata entity ID (e.g., Q42)"
                ),
                ToolParameter(
                    name="order_by_degree",
                    type="boolean",
                    description="Whether to order properties by degree",
                    required=False,
                    default=False
                ),
                ToolParameter(
                    name="increase_limit",
                    type="boolean",
                    description="Whether to increase the number of results shown",
                    required=False,
                    default=False
                ),
                ToolParameter(
                    name="include_properties",
                    type="boolean",
                    description="Whether to include detailed properties information",
                    required=False,
                    default=True
                )
            ],
            return_type="object",
            return_description="Detailed structured description of the input entity with a human-readable label, natural language description, and main properties (value-like characteristics of this entity) and relationships with neighboring nodes."
        )

    async def _fetch_property_details_parallel(self, property_ids: List[str]) -> tuple[Dict[str, Dict[str, str]], List[str]]:
        """Fetch property names and descriptions in parallel for multiple property IDs."""
        
        async def fetch_single_prop(prop_id: str) -> Tuple[str, Dict[str, str], Optional[str]]:
            try:
                prop_api_data = await wikidata_api.get_property(prop_id)
                labels = prop_api_data.get('labels', {})
                descriptions = prop_api_data.get('descriptions', {})
                
                # Labels and descriptions are usually strings, not dicts
                prop_name = labels.get('en', prop_id)
                prop_desc = descriptions.get('en', 'No description available')
                
                return prop_id, {
                    'name': prop_name,
                    'description': prop_desc
                }, None
            except Exception as e:
                error_msg = f"Error fetching property {prop_id}: {e}"
                print(error_msg)
                return prop_id, {
                    'name': prop_id,
                    'description': 'No description available'
                }, error_msg

        tasks = [fetch_single_prop(prop_id) for prop_id in property_ids]
        results = await asyncio.gather(*tasks)
        
        prop_details = {}
        errors = []
        for prop_id, prop_data, error in results:
            prop_details[prop_id] = prop_data
            if error:
                errors.append(error)
        
        return prop_details, errors
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Get comprehensive information about a Wikidata entity."""
        entity_id = kwargs.get("entity_id")
        order_by_degree = kwargs.get("order_by_degree", False)
        increase_limit = kwargs.get("increase_limit", False)
        include_properties = kwargs.get("include_properties", True)
        
        if not entity_id:
            raise ValueError("entity_id is required")
        
        # Initialize error tracking
        errors = []
        partial_data = False
        
        try:
            api_data = await wikidata_api.get_entity(entity_id)
            entity = convert_api_entity_to_model(api_data)
        except Exception as e:
            error_msg = f"Failed to fetch entity {entity_id}: {e}"
            errors.append(error_msg)
            raise ValueError(error_msg)
        
        # Basic entity information
        result = {
            "id": entity.id,
            "label": entity.label,
            "description": entity.description,
            "aliases": entity.aliases,
            "statement_count": len(entity.statements),
            "link": entity.link,
            "errors": errors,
            "partial_data": partial_data
        }
        
        # Add properties information if requested
        if include_properties and entity.statements:
            # Fetch property details for all statements in parallel
            prop_ids = list(entity.statements.keys())
            prop_details, prop_errors = await self._fetch_property_details_parallel(prop_ids)
            errors.extend(prop_errors)
            if prop_errors:
                partial_data = True

            limit = self.entity_limits.get(entity_id, self.initial_limit)
            if increase_limit:
                limit += self.increment
            
            self.entity_limits[entity_id] = limit

            result.update({
                "statements": entity.statements,
                "property_details": prop_details,
                "limit": limit,
                "order_by_degree": order_by_degree,
                "errors": errors,
                "partial_data": partial_data
            })

        return result

    def format_result(self, result: Dict[str, Any]) -> str:
        """Format the result into a readable, concise string."""
        if not result:
            return "Entity not found."
        
        # Basic entity information
        entity_label = result.get('label', result.get('id', 'N/A'))
        entity_id = result.get('id', 'N/A')
        description = result.get('description', 'N/A')
        statement_count = result.get('statement_count', 0)
        
        summary = f"Entity: {entity_label} ({entity_id})\n"
        summary += f"Description: {description[:100]}{'...' if len(description) > 100 else ''}\n"
        summary += f"Total statements: {statement_count}\n"
        
        # Add error information if present
        errors = result.get('errors', [])
        partial_data = result.get('partial_data', False)
        if errors:
            summary += f"⚠️ WARNING: {len(errors)} errors occurred during data retrieval.\n"
            if partial_data:
                summary += "Some data may be incomplete due to API failures.\n"
            # Include first few errors for context
            if len(errors) <= 3:
                summary += f"Errors: {'; '.join(errors)}\n"
            else:
                summary += f"First 3 errors: {'; '.join(errors[:3])}...\n"
        
        # Add properties information if available
        statements = result.get("statements")
        if statements:
            prop_details = result.get("property_details", {})
            limit = result.get("limit", 10)
            order_by_degree = result.get("order_by_degree", False)

            ordered_props = order_properties_by_degree(statements, enabled=order_by_degree)
            
            summary += f"\nTop {min(limit, len(ordered_props))} of {len(ordered_props)} properties (ordered by degree: {order_by_degree}):\n"
            for i, prop_id in enumerate(ordered_props[:limit]):
                prop_info = prop_details.get(prop_id, {'name': prop_id, 'description': 'No description available'})
                prop_name = prop_info.get('name', prop_id)
                prop_desc = prop_info.get('description', 'No description available')
                # Show first 100 chars of description
                desc_preview = prop_desc[:100] + ('...' if len(prop_desc) > 100 else '')
                
                # Get values for this property
                prop_statements = statements.get(prop_id, [])
                values_display = []
                import asyncio
                for stmt in prop_statements[:3]:  # Show top 3 values
                    val = stmt.value
                    
                    # Manual sync-like call to helper since format_result is not async
                    # Use shared helper for full qualifier support
                    qualifier_str = _format_qualifiers(stmt)
                    
                    rank_str = f" ({stmt.rank})" if stmt.rank != "normal" else ""
                    
                    val_str = str(val)
                    values_display.append(f"{val_str}{qualifier_str}{rank_str}")
                
                values_str = ", ".join(values_display)
                if len(prop_statements) > 3:
                    values_str += ", ..."
                
                summary += f"  {i+1}. {prop_name} ({prop_id}): {values_str} | {desc_preview}\n"
        
        return summary.strip()

class GetPropertyInfoTool(Tool):
    """Tool for getting information about a Wikidata property."""
    
    def __init__(self):
        super().__init__(
            name="get_property_info",
            description="Retrieve metabolic definition and datatype of a Wikidata property (e.g., P31)."
        )
    
    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="property_id",
                    type="string",
                    description="Wikidata property ID (e.g., P31)"
                )
            ],
            return_type="object",
            return_description="Structured information about the Wikidata property, including its ID, label, description, datatype, and link to the property page."
        )
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Get information about a Wikidata property."""
        property_id = kwargs.get("property_id")
        if not property_id:
            raise ValueError("property_id is required")
        
        try:
            api_data = await wikidata_api.get_property(property_id)
            prop = convert_api_property_to_model(api_data)
            return {
                "id": prop.id,
                "label": prop.label,
                "description": prop.description,
                "datatype": prop.datatype,
                "link": prop.link,
                "errors": [],
                "partial_data": False
            }
        except Exception as e:
            error_msg = f"Failed to fetch property {property_id}: {e}"
            return {
                "id": property_id,
                "label": property_id,
                "description": "Failed to fetch description",
                "datatype": "unknown",
                "link": f"https://www.wikidata.org/wiki/Property:{property_id}",
                "errors": [error_msg],
                "partial_data": True
            }

    def format_result(self, result: Dict[str, Any]) -> str:
        """Format the result into a readable, concise string."""
        if not result:
            return "Property not found."
        
        prop_label = result.get('label', 'N/A')
        prop_id = result.get('id', 'N/A')
        datatype = result.get('datatype', 'N/A')
        description = result.get('description', 'No description available')
        
        summary = f"Property: {prop_label} ({prop_id})\n"
        summary += f"Type: {datatype}\n"
        summary += f"Description: {description}"
        
        # Add error information if present
        errors = result.get('errors', [])
        partial_data = result.get('partial_data', False)
        if errors:
            summary += f"\n⚠️ WARNING: {len(errors)} errors occurred during property retrieval."
            if partial_data:
                summary += " Some data may be incomplete due to API failures."
            # Include first few errors for context
            if len(errors) <= 3:
                summary += f" Errors: {'; '.join(errors)}"
            else:
                summary += f" First 3 errors: {'; '.join(errors[:3])}..."
        
        return summary

class SearchEntitiesTool(Tool):
    """Tool for searching Wikidata entities by text query with detailed information."""
    
    def __init__(self):
        super().__init__(
            name="search_entities",
            description="Search for entities by keyword. Useful for finding initial IDs when starting exploration."
        )
        self.query_limits = {}
        self.initial_limit = 5
        self.increment = 5
        self.prop_limits = {}
        self.initial_prop_limit = 20
        self.prop_increment = 20
    
    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="query",
                    type="string",
                    description="Text query to search for"
                ),
                ToolParameter(
                    name="increase_limit",
                    type="boolean",
                    description=f"Whether to increase the number of results shown (increments by {self.increment})",
                    required=False,
                    default=False
                ),
                ToolParameter(
                    name="include_properties",
                    type="boolean",
                    description="Whether to include main properties for each found entity",
                    required=False,
                    default=False
                ),
                ToolParameter(
                    name="increase_prop_limit",
                    type="boolean",
                    description=f"Whether to increase the number of properties shown per entity (increments by {self.prop_increment})",
                    required=False,
                    default=False
                )
            ],
            return_type="array",
            return_description="List of search results with IDs, labels, descriptions, and optionally main properties"
        )

    async def _get_qualifier_summary(self, stmt) -> str:
        """Extract a short summary of qualifiers from a statement (legacy/internal use)."""
        qualifier_str = _format_qualifiers(stmt)
        rank_str = f" ({stmt.rank})" if stmt.rank != "normal" else ""
        return f"{qualifier_str}{rank_str}"

    async def _fetch_single_property(self, prop_id: str) -> Tuple[str, Dict[str, str], Optional[str]]:
        """Fetch a single property's details."""
        try:
            prop_api_data = await wikidata_api.get_property(prop_id)
            labels = prop_api_data.get('labels', {})
            descriptions = prop_api_data.get('descriptions', {})
            
            # Labels and descriptions are usually strings, not dicts
            prop_name = labels.get('en', prop_id)
            prop_desc = descriptions.get('en', 'No description available')
            
            return prop_id, {
                'name': prop_name,
                'description': prop_desc
            }, None
        except Exception as e:
            error_msg = f"Error fetching property {prop_id}: {e}"
            print(error_msg)
            return prop_id, {
                'name': prop_id,
                'description': 'No description available'
            }, error_msg

    async def _fetch_entity_properties(self, entity_id: str, limit: int) -> Dict[str, Any]:
        """Fetch properties for a single entity."""
        errors = []
        try:
            api_data = await wikidata_api.get_entity(entity_id)
            entity = convert_api_entity_to_model(api_data)
            
            if not entity.statements:
                return {"statements": {}, "property_details": {}, "errors": errors}
            
            # Get top properties by degree
            ordered_props = order_properties_by_degree(entity.statements, enabled=True)
            top_props = ordered_props[:limit]
            
            # Fetch details for top properties in parallel
            tasks = [self._fetch_single_property(prop_id) for prop_id in top_props]
            property_results = await asyncio.gather(*tasks)
            
            prop_details = {}
            for prop_id, prop_info, error in property_results:
                prop_details[prop_id] = prop_info
                if error:
                    errors.append(error)
            
            return {
                "statements": {prop_id: entity.statements[prop_id] for prop_id in top_props if prop_id in entity.statements},
                "property_details": prop_details,
                "errors": errors
            }
        except Exception as e:
            error_msg = f"Error fetching entity {entity_id}: {e}"
            print(error_msg)
            errors.append(error_msg)
            return {"statements": {}, "property_details": {}, "errors": errors}
    
    async def execute(self, **kwargs) -> List[Dict[str, Any]]:
        """Search for Wikidata entities by text query."""
        query = kwargs.get("query")
        increase_limit = kwargs.get("increase_limit", False)
        include_properties = kwargs.get("include_properties", False)
        increase_prop_limit = kwargs.get("increase_prop_limit", False)
        # The API limit is not the same as the display limit
        limit = kwargs.get("limit", 50)
        
        if not query:
            raise ValueError("query is required")
        
        # Initialize error tracking
        all_errors = []
        partial_data = False
        
        try:
            api_data = await wikidata_api.search_entities(query, limit)
            results = convert_api_search_to_model(api_data)
        except Exception as e:
            error_msg = f"Failed to search entities for query '{query}': {e}"
            all_errors.append(error_msg)
            raise ValueError(error_msg)

        display_limit = self.query_limits.get(query, self.initial_limit)
        if increase_limit:
            display_limit += self.increment
        self.query_limits[query] = display_limit
        
        prop_limit = self.prop_limits.get(query, self.initial_prop_limit)
        if increase_prop_limit:
            prop_limit += self.prop_increment
        self.prop_limits[query] = prop_limit
        
        # Get the results to process
        results_to_process = results[:display_limit]
        
        # Prepare basic entity data for all results
        enhanced_results = []
        for result in results_to_process:
            entity_data = {
                "id": result.id,
                "label": result.label,
                "description": result.description,
                "url": result.url,
                "limit": display_limit,
                "query": query,
                "include_properties": include_properties,
                "prop_limit": prop_limit,
                "errors": [],
                "partial_data": False
            }
            enhanced_results.append(entity_data)
        
        # Fetch properties in parallel if requested
        if include_properties and results_to_process:
            # Create tasks for parallel property fetching
            property_tasks = [
                self._fetch_entity_properties(result.id, prop_limit) 
                for result in results_to_process
            ]
            
            # Execute all property fetching tasks in parallel
            properties_results = await asyncio.gather(*property_tasks)
            
            # Update enhanced_results with property data
            for i, props_data in enumerate(properties_results):
                entity_errors = props_data.pop("errors", [])
                enhanced_results[i].update(props_data)
                enhanced_results[i]["errors"] = entity_errors
                enhanced_results[i]["partial_data"] = bool(entity_errors)
                all_errors.extend(entity_errors)
                if entity_errors:
                    partial_data = True
        
        # Add global error information to first result for summary
        if enhanced_results:
            enhanced_results[0]["global_errors"] = all_errors
            enhanced_results[0]["global_partial_data"] = partial_data
        
        return enhanced_results

    def format_result(self, result: List[Dict[str, Any]]) -> str:
        """Format the result into a readable, concise string."""
        if not result:
            return "No entities found."
        
        limit = result[0].get("limit", 2)
        query = result[0].get("query")
        
        # Only show top 2 to keep context concise
        display_results = result[:2]
        summary = f"Search for '{query}' found {len(result)} entities. Top {len(display_results)}:\n"
        
        for i, entity in enumerate(display_results):
            summary += f"- {entity.get('label', 'N/A')} ({entity.get('id', 'N/A')}): {entity.get('description', 'N/A')}\n"
            
        if len(result) > 2:
             summary += f"... and {len(result) - 2} more results."
            
        return summary.strip()

# Legacy sync wrapper functions for backward compatibility
async def get_entity_info_async(entity_id: str) -> WikidataEntity:
    """Get basic information about a Wikidata entity using the async API."""
    api_data = await wikidata_api.get_entity(entity_id)
    return convert_api_entity_to_model(api_data)

def get_entity_info(entity_id: str) -> WikidataEntity:
    """Get basic information about a Wikidata entity (sync wrapper)."""
    return asyncio.run(get_entity_info_async(entity_id))

async def get_property_info_async(property_id: str) -> WikidataProperty:
    """Get information about a Wikidata property using the async API."""
    api_data = await wikidata_api.get_property(property_id)
    return convert_api_property_to_model(api_data)

def get_property_info(property_id: str) -> WikidataProperty:
    """Get information about a Wikidata property (sync wrapper)."""
    return asyncio.run(get_property_info_async(property_id))

async def search_entities_async(query: str, limit: int = 10) -> List[SearchResult]:
    """Search for Wikidata entities by text query using the async API."""
    api_data = await wikidata_api.search_entities(query, limit)
    return convert_api_search_to_model(api_data)

def search_entities(query: str, limit: int = 10) -> List[SearchResult]:
    """Search for Wikidata entities by text query (sync wrapper)."""
    return asyncio.run(search_entities_async(query, limit))

if __name__ == "__main__":
    """Test cases for base tools with result formatting."""
    import asyncio
    import traceback
    
    async def main():
        """Run test cases for base tools and their format_result methods."""
        print("=== Testing Wikidata Base Tools and Result Formatting ===\n")
        
        # Test 1: GetEntityInfoTool
        print("1. Testing GetEntityInfoTool...")
        try:
            tool = GetEntityInfoTool()
            result = await tool.execute(entity_id='Q42')
            formatted_result = tool.format_result(result)
            print(f"   ✓ GetEntityInfoTool execution successful for 'Douglas Adams' (Q42).")
            print(f"   - Formatted result: {formatted_result}")
        except Exception as e:
            print(f"   ✗ Error: {e}")
            traceback.print_exc()
        
        print()
        
        # Test 2: GetPropertyInfoTool
        print("2. Testing GetPropertyInfoTool...")
        try:
            tool = GetPropertyInfoTool()
            result = await tool.execute(property_id='P31')
            formatted_result = tool.format_result(result)
            print(f"   ✓ GetPropertyInfoTool execution successful for 'instance of' (P31).")
            print(f"   - Formatted result: {formatted_result}")
        except Exception as e:
            print(f"   ✗ Error: {e}")
            traceback.print_exc()
        
        print()
        
        # Test 3: SearchEntitiesTool
        print("3. Testing SearchEntitiesTool...")
        try:
            tool = SearchEntitiesTool()
            result = await tool.execute(query='Douglas Adams', limit=5)
            formatted_result = tool.format_result(result)
            print(f"   ✓ SearchEntitiesTool execution successful for 'Douglas Adams'.")
            print(f"   - Formatted result: {formatted_result}")
            
            # Test with properties
            print("   - Testing with properties...")
            result_with_props = await tool.execute(query='Douglas Adams', include_properties=True, limit=3)
            formatted_result_with_props = tool.format_result(result_with_props)
            print(f"   - Formatted result with properties: {formatted_result_with_props}")
            
        except Exception as e:
            print(f"   ✗ Error: {e}")
            traceback.print_exc()
            
        print()

        # Test 4: Handling not found cases
        print("4. Testing not found cases...")
        
        # Test GetEntityInfoTool with empty result
        entity_tool = GetEntityInfoTool()
        formatted_entity_not_found = entity_tool.format_result({})
        print(f"   - Formatted result for non-existent entity: {formatted_entity_not_found}")

        # Test GetPropertyInfoTool with empty result
        property_tool = GetPropertyInfoTool()
        formatted_property_not_found = property_tool.format_result({})
        print(f"   - Formatted result for non-existent property: {formatted_property_not_found}")

        # Test SearchEntitiesTool with empty result
        search_tool = SearchEntitiesTool()
        formatted_search_not_found = search_tool.format_result([])
        print(f"   - Formatted result for no search results: {formatted_search_not_found}")

        print("\n=== All tests completed ===")
    
    # Run the main function
    asyncio.run(main())
