from wikidata.client import Client
from typing import Dict, Any, List, Optional
import asyncio
import aiohttp
import pprint
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from ...utils.throttling import GlobalThrottler

# Global Wikidata throttler
wikidata_throttler = GlobalThrottler.get("wikidata", min_delay=0.1)

# Ensure cache directory exists and is writable
import os
os.environ['HF_HOME'] = "/DATA/RoboData/cache/huggingface"
os.makedirs(os.environ['HF_HOME'], exist_ok=True)

# Global model instance (lazy loaded)
_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        try:
            # Use a lightweight, high-performance model
            _embedding_model = SentenceTransformer('all-MiniLM-L6-v2', cache_folder=os.environ['HF_HOME'])
        except Exception as e:
            print(f"Warning: Failed to load embedding model: {e}")
            return None
    return _embedding_model

#TODO: Improve modeling of entity and property data structures, for now they're just dicts (with filtered values)

class WikidataRestAPI:
    """Wrapper for Wikidata API using wikidata library."""
    
    def __init__(self):
        self.client = Client()
        self.model = None
        
    def _get_embedding_model(self):
        if self.model is None:
            self.model = get_embedding_model()
        return self.model
    
    def _process_claims(self, raw_claims: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Process raw claims into a structured format with datavalue ids as keys."""
        processed_claims = {}
        
        for prop, claims in raw_claims.items():
            processed_claims[prop] = {}
            for claim in claims:
                datavalue = claim["mainsnak"].get("datavalue")
                
                # Determine the key for this claim
                if datavalue:
                    if datavalue.get("type") == "wikibase-entityid":
                        # Entity reference - use entity ID as key
                        key = datavalue["value"]["id"]
                    else:
                        # Native type - use the value itself as key
                        value = datavalue["value"]
                        key = str(value) if not isinstance(value, str) else value
                else:
                    # No datavalue - use a placeholder
                    key = "no_value"
                
                # Store the claim data with the key
                processed_claims[prop][key] = {
                    "property_id": claim["mainsnak"]["property"],
                    "datavalue": datavalue,
                    "datatype": claim["mainsnak"]["datatype"],
                    "qualifiers": {
                        qualifier_id: qualifier_data
                        for qualifier_id, qualifier_data in claim.get("qualifiers", {}).items()
                    }
                }
        
        return processed_claims

    def _process_raw_entity(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process raw API data for an entity."""
        eid = data.get('id', '')
        labels = {lang: label["value"] for lang, label in data.get("labels", {}).items()}
        descriptions = {lang: desc["value"] for lang, desc in data.get("descriptions", {}).items()}
        aliases = {lang: [alias["value"] for alias in v_aliases] for lang, v_aliases in data.get("aliases", {}).items()}
        
        statements = self._process_claims(data.get('claims', {}))
        
        return {
            'id': eid,
            'labels': labels,
            'descriptions': descriptions,
            'aliases': aliases,
            'statements': statements,
            'pageid': data.get("pageid", 0),
            'sitelinks': data.get("sitelinks", {}),
            'link': f"https://www.wikidata.org/wiki/{eid}"
        }
        
    async def get_entity(self, entity_id: str) -> Dict[str, Any]:
        """Get entity data."""
        try:
            await wikidata_throttler.throttle()
            loop = asyncio.get_event_loop()
            entity = await loop.run_in_executor(None, self.client.get, entity_id, True)
            return self._process_raw_entity(entity.data)
        except Exception as e:
            raise ValueError(f"Failed to get entity {entity_id}: {str(e)}")

    async def get_entities(self, entity_ids: List[str]) -> List[Dict[str, Any]]:
        """Batch fetch multiple entities using the MediaWiki API."""
        if not entity_ids:
            return []
        
        results = []
        headers = {'User-Agent': 'RoboData/1.0 (https://github.com/yourusername/RoboData; your@email.com)'}
        
        # Chunks of 50 (MediaWiki API limit)
        for i in range(0, len(entity_ids), 50):
            chunk = entity_ids[i:i+50]
            ids_str = "|".join(chunk)
            
            params = {
                'action': 'wbgetentities',
                'ids': ids_str,
                'format': 'json',
                'languages': 'en'
            }
            
            await wikidata_throttler.throttle()
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get("https://www.wikidata.org/w/api.php", params=params) as response:
                    data = await response.json()
                    entities = data.get('entities', {})
                    for eid, edata in entities.items():
                        if 'missing' not in edata:
                            results.append(self._process_raw_entity(edata))
        return results
    
    async def get_entity_statements(self, entity_id: str, property_id: Optional[str] = None) -> Dict[str, Any]:
        """Get statements for an entity, optionally filtered by property."""
        loop = asyncio.get_event_loop()
        entity = await loop.run_in_executor(None, self.client.get, entity_id, True)
        
        raw_claims = entity.data.get('claims', {})
        if property_id and property_id in raw_claims:
            raw_claims = {property_id: raw_claims[property_id]}
        
        return self._process_claims(raw_claims)
    
    async def search_entities(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Search entities using the REST API with semantic reranking."""
        try:
            # 1. Fetch a larger candidate pool (e.g., 50) using Query Relaxation
            fetch_limit = 50
            headers = {'User-Agent': 'RoboData/1.0 (https://github.com/yourusername/RoboData; your@email.com)'}
            
            candidates = []
            search_attempts = [query]
            
            # Create relaxation attempts (remove last word incrementally)
            words = query.split()
            if len(words) > 1:
                current_words = words
                while len(current_words) > 1:
                    current_words = current_words[:-1]
                    search_attempts.append(" ".join(current_words))
            
            async with aiohttp.ClientSession(headers=headers) as session:
                url = "https://www.wikidata.org/w/api.php"
                
                for attempt_query in search_attempts:
                    try:
                        params = {
                            'action': 'wbsearchentities',
                            'search': attempt_query,
                            'language': 'en',
                            'format': 'json',
                            'limit': fetch_limit
                        }
                        
                        await wikidata_throttler.throttle()
                        async with session.get(url, params=params) as response:
                            data = await response.json()
                            results = data.get('search', [])
                            if results:
                                candidates = results
                                # Debug print removed
                                break # Stop if we found something
                    except Exception as e:
                         print(f"Warning: Search attempt '{attempt_query}' failed: {e}")
                         
            if not candidates:
                return []
                
            # 2. Batch Fetch Entity Details (to get sitelinks count for popularity)
            candidate_ids = [c['id'] for c in candidates if 'id' in c]
            sitelinks_map = {}
            descriptions_map = {}
            
            if candidate_ids:
                try:
                    # Wikidata API limits to 50 IDs per request, which matches our fetch_limit
                    ids_str = "|".join(candidate_ids[:50])
                    async with aiohttp.ClientSession(headers=headers) as session:
                        url = "https://www.wikidata.org/w/api.php"
                        params = {
                            'action': 'wbgetentities',
                            'ids': ids_str,
                            'format': 'json',
                            'props': 'sitelinks|descriptions|labels', # Fetch minimal needed props
                            'languages': 'en'
                        }
                        
                        await wikidata_throttler.throttle()
                        async with session.get(url, params=params) as response:
                            entity_data = await response.json()
                            entities = entity_data.get('entities', {})
                            
                            for eid, data in entities.items():
                                # Get sitelinks count
                                sitelinks = data.get('sitelinks', {})
                                sitelinks_map[eid] = len(sitelinks)
                                
                                # Use better description if available (sometimes search result desc is truncated/missing)
                                if 'descriptions' in data and 'en' in data['descriptions']:
                                    descriptions_map[eid] = data['descriptions']['en']['value']
                except Exception as e:
                     print(f"Warning: Failed to fetch batch entity details: {e}")

            # 3. Semantic Reranking with Popularity Boost
            try:
                model = self._get_embedding_model()
                
                if model is None:
                    # Fallback to simple popularity ranking without semantic filtering
                    # This happens if sentence-transformers failed to load
                    print("Warning: Semantic model not available, falling back to popularity ranking")
                    
                    if not candidates:
                         return []
                         
                    # Simple popularity sort
                    for c in candidates:
                         eid = c.get('id')
                         c['sitelinks'] = sitelinks_map.get(eid, 0)
                         c['final_score'] = c['sitelinks']
                         
                    return sorted(candidates, key=lambda x: x['sitelinks'], reverse=True)[:limit]

                candidate_texts = []
                for c in candidates:
                    eid = c.get('id')
                    label = c.get('label', '')
                    # Prefer detailed description from batch fetch, fallback to search result
                    desc = descriptions_map.get(eid, c.get('description', ''))
                    
                    text = f"{label} (Description: {desc})" if desc else label
                    candidate_texts.append(text)
                    
                    # Update candidate description for display clarity
                    if eid in descriptions_map:
                         c['description'] = descriptions_map[eid]
                
                # Compute embeddings
                query_embedding = model.encode([query])
                candidate_embeddings = model.encode(candidate_texts)
                
                # Compute Similarity
                similarities = cosine_similarity(query_embedding, candidate_embeddings)[0]
                
                # Rank
                ranked_indices = np.argsort(similarities)[::-1]
                
                # Hybrid Ranking with Dynamic Boost
                final_scores = []
                
                # Determine "ambiguity" or "specificity" from the distribution of similarities
                # If the top candidate is VERY unique (high sim, distinct from others), we trust it more.
                # If many candidates are similar, we trust popularity.
                
                # Fix: Need to access similarities using the sorted indices
                max_sim = float(similarities[ranked_indices[0]]) if len(similarities) > 0 else 0
                
                # GLOBAL DAMPING LOGIC
                # If the best semantic match is very high (e.g. > 0.85), it implies the query is specific.
                # In that case, we should suppress the influence of "popularity" (sitelinks) across the board.
                # If max_sim is low (< 0.75), the query is ambiguous, so popularity should guide us.
                
                popularity_weight = 1.0
                if max_sim > 0.8:
                    # Linear decay: 1.0 at 0.8 -> 0.0 at 0.95
                    popularity_weight = max(0.0, (0.95 - max_sim) / 0.15)
                
                # Minimum weight of 0.2 to keeps slightly favoring popular items in ties
                popularity_weight = max(0.2, popularity_weight)
                
                for i, candidate in enumerate(candidates):
                    semantic_score = float(similarities[i])
                    eid = candidate.get('id')
                    sitelinks_count = sitelinks_map.get(eid, 0)
                    candidate['sitelinks'] = sitelinks_count
                    
                    # POPULARITY BOOST LOGIC
                    # Base boost from sitelinks
                    raw_boost_amount = (np.log10(sitelinks_count + 1) * 0.25)
                    
                    # Apply global damping to the boost amount
                    final_boost = 1.0 + (raw_boost_amount * popularity_weight)
                    
                    popularity_boost = final_boost
                    final_score = semantic_score * popularity_boost
                    final_scores.append(final_score)
                    
                    candidate['semantic_score'] = semantic_score
                    candidate['popularity_boost'] = popularity_boost
                    candidate['final_score'] = final_score
                    
                    candidate['semantic_score'] = semantic_score
                    candidate['popularity_boost'] = popularity_boost
                    candidate['final_score'] = final_score

                # Rank by Final Score
                ranked_indices = np.argsort(final_scores)[::-1]
                
                top_results = []
                for idx in ranked_indices[:limit]:
                    top_results.append(candidates[idx])
                    
                return top_results

            except Exception as e:
                print(f"Semantic reranking failed: {e}")
                return candidates[:limit]

        except Exception as e:
            raise ValueError(f"Failed to search entities: {str(e)}")
    
    async def get_property(self, property_id: str) -> Dict[str, Any]:
        """Get property information."""
        try:
            await wikidata_throttler.throttle()
            loop = asyncio.get_event_loop()
            prop = await loop.run_in_executor(None, self.client.get, property_id, True)
            
            labels = {lang: label["value"] for lang, label in prop.data.get("labels", {}).items()}
            descriptions = {lang: desc["value"] for lang, desc in prop.data.get("descriptions", {}).items()}
            aliases = {lang: [alias["value"] for alias in aliases] for lang, aliases in prop.data.get("aliases", {}).items()}
            
            return {
            'id': prop.id,
            'labels': labels,
            'descriptions': descriptions,
            'aliases': aliases,
            'datatype': prop.data.get('datatype', 'unknown'),
            'pageid': prop.data.get("pageid"),
            'sitelinks': prop.data.get("sitelinks", {}),
            'link': f"https://www.wikidata.org/wiki/{prop.id}"
            }
        except Exception as e:
            raise ValueError(f"Failed to get property {property_id}: {str(e)}")

# Global instance
wikidata_api = WikidataRestAPI()

if __name__ == "__main__":
    async def main():
        """Run test cases without testing infrastructure."""
        api = WikidataRestAPI()
        
        print("=== Testing WikidataRestAPI ===\n")
        
        # Test 1: Get entity Douglas Adams (Q42)
        print("1. Getting entity data for Douglas Adams (Q42)...")
        try:
            result = await api.get_entity('Q42')
            print(f"   ID: {result['id']}")
            print(f"   English label: {result['labels'].get('en', 'N/A')}")
            print(f"   Number of statements: {len(result['statements'])}")
            pprint.pp(result["labels"])
        except Exception as e:
            print(f"   Error: {e}")
        
        print()
        
        # Test 2: Get entity statements for instance of (P31)
        print("2. Getting statements for Douglas Adams P31 (instance of)...")
        try:
            result = await api.get_entity_statements('Q42', 'P31')
            print(f"   Found P31 statements: {'P31' in result}")
            if 'P31' in result:
                print(f"   Number of P31 values: {len(result['P31'])}")
                pprint.pp(result['P31'])
                # Check if human (Q5) is in the values
                if 'Q5' in result['P31']:
                    print("   ✓ Douglas Adams is confirmed as human (Q5)")
        except Exception as e:
            print(f"   Error: {e}")
        
        print()
        
        # Test 3: Get all statements
        print("3. Getting all statements for Douglas Adams...")
        try:
            result = await api.get_entity_statements('Q42')
            print(f"   Total properties: {len(result)}")
            common_props = ['P31', 'P106', 'P569']
            for prop in common_props:
                if prop in result:
                    print(f"   ✓ Has {prop}: {len(result[prop])} values")
        except Exception as e:
            print(f"   Error: {e}")
        
        print()
        
        # Test 4: Search entities
        print("4. Searching for 'Douglas Adams'...")
        try:
            result = await api.search_entities('Douglas Adams', limit=5)
            print(f"   Found {len(result)} results")
            if result:
                first = result[0]
                print(f"   First result: {first['id']} - {first['label']}")
        except Exception as e:
            print(f"   Error: {e}")
        
        print()
        
        # Test 5: Get property info
        print("5. Getting property info for P31 (instance of)...")
        try:
            result = await api.get_property('P31')
            print(f"   Property ID: {result['id']}")
            print(f"   English label: {result['labels'].get('en', "N/A")}")
            print(f"   Data type: {result['datatype']}")
        except Exception as e:
            print(f"   Error: {e}")
        
        print()
        
        # Test 6: Test empty search
        print("6. Testing with rare query...")
        try:
            result = await api.search_entities('xyzabcnonexistentquery123', limit=1)
            print(f"   Results for rare query: {len(result)}")
        except Exception as e:
            print(f"   Error: {e}")
        

        # Test 7: Test getting non existing entity
        print("7. Testing with non existing entity...")
        try:
            result = await api.get_entity('Q99999999')
            print(f"   Results for non existing entity: {len(result)}")
            pprint.pp(result)
        except Exception as e:
            #Print type of exception
            print(f"   Error: {e.__class__.__name__} - {str(e)}")
            #Print the error message
            print(f"   Error: {e}")


        print("8. Getting property info for non-existing property P9999999...")
        try:
            result = await api.get_property('P9999999')
            print(f"   Property ID: {result['id']}")
            print(f"   English label: {result['labels'].get('en', 'N/A')}")
            print(f"   Data type: {result['datatype']}")
        except Exception as e:
            print(f"   Error: {e}")

        print("\n=== All tests completed ===")
    
    # Run the main function
    asyncio.run(main())
