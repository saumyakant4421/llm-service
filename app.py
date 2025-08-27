from flask import Flask, request, Response
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
import firebase_admin
from firebase_admin import credentials, firestore
from dotenv import load_dotenv
import os
import json
import logging
import numpy as np
from scipy.spatial.distance import cosine
import re
import requests
from google.api_core.exceptions import GoogleAPIError, RetryError
import time # Import time for performance logging

# Initialize Flask app
app = Flask(__name__)
CORS(app, resources={r"/api/*": {
    "origins": ["http://localhost:3000"],
    "methods": ["GET", "POST", "OPTIONS"],
    "allow_headers": ["Content-Type", "Authorization"]
}})

# Initialize Flask-Limiter
# Increased limits significantly for testing. Adjust for production as needed.
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=["5000 per day", "500 per minute"] # Very high limits for development
)
limiter.init_app(app)

# Set up logging
# Changed logging level to DEBUG to see detailed performance logs
logging.basicConfig(level=logging.DEBUG, filename="app.log", format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
FIREBASE_CREDENTIALS_PATH = os.getenv("FIREBASE_CREDENTIALS_PATH")

# Validate environment variables
if not all([GEMINI_API_KEY, TMDB_API_KEY, FIREBASE_CREDENTIALS_PATH]):
    logger.error("Missing environment variables. Ensure GEMINI_API_KEY, TMDB_API_KEY, FIREBASE_CREDENTIALS_PATH are set.")
    raise ValueError("Missing required environment variables")

# Initialize Gemini API
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config={
        "max_output_tokens": 2048, # Increased max output tokens for more recommendations and full JSON
        "temperature": 0.7,
        "top_p": 0.9,
        "response_mime_type": "application/json" # Keeping this, but handling cases where Gemini might not strictly adhere
    },
    safety_settings=[
        {"category": HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, "threshold": HarmBlockThreshold.BLOCK_LOW_AND_ABOVE},
        {"category": HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, "threshold": HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE},
        {"category": HarmCategory.HARM_CATEGORY_HATE_SPEECH, "threshold": HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE},
        {"category": HarmCategory.HARM_CATEGORY_HARASSMENT, "threshold": HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE}
    ]
)

# Initialize Firebase
try:
    cred = credentials.Certificate(FIREBASE_CREDENTIALS_PATH)
    firebase_admin.initialize_app(cred)
    db = firestore.client()
    logger.info("Firebase initialized successfully.")
except Exception as e:
    logger.critical(f"Failed to initialize Firebase: {e}")
    raise

# TMDb genre ID to name mapping (you can fetch this dynamically or hardcode)
TMDB_GENRE_MAP = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime",
    99: "Documentary", 18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History",
    27: "Horror", 10402: "Music", 9648: "Mystery", 10749: "Romance", 878: "Science Fiction",
    10770: "TV Movie", 53: "Thriller", 10752: "War", 37: "Western"
}

def get_genre_name_from_id(genre_id):
    """Returns the genre name for a given TMDB genre ID."""
    return TMDB_GENRE_MAP.get(genre_id, "Unknown")

# Prompt template for chat recommendations
CHAT_PROMPT = """
You are a friendly, conversational, and empathetic movie recommendation expert for Streamverse.
Your goal is to make the user feel like they are talking to a knowledgeable and helpful friend.
Based on the user's query, their watchlist, watched movies, and relevant past chat history,
suggest **10 to 15 diverse and high-quality movies** that strictly match the query's criteria.
I will then carefully select the best 5 from your list to present to the user.

**Crucial Constraints to Follow Strictly:**
- For queries specifying a decade (e.g., '90s'), only include movies released between {decade_start} and {decade_end}.
- For queries specifying genres (e.g., 'thriller', 'space'), ensure movies are high-budget, critically acclaimed films that fit those genres.
- For queries specifying an actor (e.g., 'Ryan Gosling'), only include movies explicitly featuring that actor.
- **NEVER** recommend animated or documentary films unless the user explicitly requests them (e.g., "animated movies" or "documentaries").
- Prioritize high-quality movies (popular, well-rated, critically acclaimed).
- Avoid recommending movies already suggested in the provided chat history or present in the user's watchlist/watched list, unless explicitly asked to provide "more like X".

Provide a conversational, engaging text response explaining *why* these specific recommendations were chosen for the user's query and preferences. If you struggle to find enough movies, acknowledge it gracefully in your text response. Follow this text response with a JSON array of the recommendations.

**Strict JSON Output Format:**
```json
{{
    "text_response": "A friendly message explaining the recommendations, considering previous chat context if applicable. For example: 'Hey there! I've found some fantastic movies for you based on your interest in X. I think you'll really enjoy these picks because...' or 'It was a bit tricky to find a perfect match for that, but I did manage to dig up a few great options for you!'",
    "recommendations": [
        {{
            "title": "Movie Title",
            "year": "Release Year (e.g., 2001)",
            "actors": ["Actor Name 1", "Actor Name 2"],
            "description": "Brief plot summary (max 2-3 sentences)",
            "justification": "A concise explanation of why this movie fits the user's query/preferences. (e.g., 'This classic perfectly captures the 90s action vibe you asked for.')"
        }},
        // ... (9 to 14 more movie objects following the exact same structure)
    ]
}}
```
**Important:** Ensure the JSON is properly formatted and contains **10 to 15** movie objects. If you cannot find that many matching movies, provide as many as you can, and I will handle filling the rest with popular movies.
"""

def generate_embedding(text):
    """Generate embedding using text-embedding-004."""
    start_time = time.time()
    try:
        result = genai.embed_content(model="models/text-embedding-004", content=text)
        logger.debug(f"Embedding generation took {time.time() - start_time:.4f} seconds for text: '{text[:50]}...'")
        return np.array(result["embedding"])
    except Exception as e:
        logger.error(f"Embedding generation failed for text: '{text[:50]}...': {str(e)}")
        return None

def enrich_movie_with_tmdb(movie):
    """Enrich movie data with TMDB tmdb_id, poster_path, and full details.
    Modifies the 'movie' dictionary in place. Returns True on success, False otherwise.
    """
    if not TMDB_API_KEY:
        logger.error("TMDB_API_KEY is not defined for TMDB enrichment.")
        return False

    title = movie.get("title")
    year = movie.get("year")
    if not title:
        logger.warning("Cannot enrich movie without a title.")
        return False

    params = {"api_key": TMDB_API_KEY, "query": title}
    if year and str(year).isdigit():
        params["primary_release_year"] = int(year)

    start_time_enrich = time.time()
    try:
        # Step 1: Search for the movie
        search_start_time = time.time()
        search_response = requests.get(f"https://api.themoviedb.org/3/search/movie", params=params)
        search_response.raise_for_status() # Raise an exception for HTTP errors
        tmdb_search_results = search_response.json().get("results", [])
        logger.debug(f"TMDB search for '{title}' took {time.time() - search_start_time:.4f} seconds.")

        best_match = None
        if tmdb_search_results:
            # Sort results to find the best match: prioritize exact title, then year, then popularity/vote count
            tmdb_search_results.sort(key=lambda x: (
                1 if x.get("title", "").lower() == title.lower() else 0, # Exact title match
                1 if (year and str(x.get("release_date", "")).startswith(str(year))) else 0, # Year match
                x.get("vote_count", 0), # Then by vote count
                x.get("popularity", 0) # Finally by popularity
            ), reverse=True)
            best_match = tmdb_search_results[0]

        if best_match:
            # Step 2: Fetch full details for the best match
            details_start_time = time.time()
            movie_details_response = requests.get(f"https://api.themoviedb.org/3/movie/{best_match['id']}", params={"api_key": TMDB_API_KEY})
            movie_details_response.raise_for_status()
            full_movie_data = movie_details_response.json()
            logger.debug(f"TMDB details fetch for '{title}' took {time.time() - details_start_time:.4f} seconds.")

            # Step 3: Fetch cast details (actors)
            credits_start_time = time.time()
            credits_response = requests.get(f"https://api.themoviedb.org/3/movie/{best_match['id']}/credits", params={"api_key": TMDB_API_KEY})
            credits_response.raise_for_status()
            credits_data = credits_response.json()
            logger.debug(f"TMDB credits fetch for '{title}' took {time.time() - credits_start_time:.4f} seconds.")


            # Enrich the original movie dict with all necessary TMDb data
            movie["tmdb_id"] = str(full_movie_data.get("id")) # Ensure ID is string
            movie["poster_path"] = full_movie_data.get("poster_path")
            movie["year"] = full_movie_data.get("release_date", "").split("-")[0] if full_movie_data.get("release_date") else year
            movie["description"] = full_movie_data.get("overview") or movie.get("description", "")
            movie["vote_average"] = full_movie_data.get("vote_average", 0)
            movie["vote_count"] = full_movie_data.get("vote_count", 0)
            movie["genres_ids"] = [g["id"] for g in full_movie_data.get("genres", [])]
            movie["genres_names"] = [g["name"] for g in full_movie_data.get("genres", [])]
            movie["actors"] = [cast_member["name"] for cast_member in credits_data.get("cast", [])[:5]] # Top 5 actors

            logger.info(f"Successfully enriched '{title}' with TMDB data (ID: {movie['tmdb_id']}). Total enrichment time: {time.time() - start_time_enrich:.4f} seconds.")
            return True
        else:
            logger.warning(f"No sufficiently good TMDB match found for '{title}' (Year: {year}). Total enrichment time: {time.time() - start_time_enrich:.4f} seconds.")
            return False
    except requests.exceptions.RequestException as e:
        logger.error(f"TMDB API call failed for '{title}': {e}. Total enrichment time: {time.time() - start_time_enrich:.4f} seconds.")
        return False
    except Exception as e:
        logger.error(f"Unexpected error during enrichment of '{title}': {e}. Total enrichment time: {time.time() - start_time_enrich:.4f} seconds.", exc_info=True)
        return False

def validate_movie(movie, query_params, is_strict_validation=True):
    """Validate movie against query constraints and quality thresholds."""
    # Movie must have been enriched with TMDB data prior to this
    if not movie.get("tmdb_id"):
        logger.debug(f"Validation failed for {movie.get('title', 'Unknown')}: Missing tmdb_id from enrichment.")
        return False

    # Quality checks (can be made less strict for fallback/broader search)
    min_vote_count = 500 if is_strict_validation else 200
    min_vote_average = 7.0 if is_strict_validation else 6.0

    if movie.get("vote_count", 0) < min_vote_count or movie.get("vote_average", 0) < min_vote_average:
        logger.debug(f"Validation failed for {movie.get('title')}: Low quality (votes: {movie.get('vote_count')}, avg: {movie.get('vote_average')}).")
        return False

    release_year = int(movie.get("year", 0)) if movie.get("year") and str(movie.get("year")).isdigit() else None
    genres_names = movie.get("genres_names", [])
    actors = movie.get("actors", [])
    query_lower = query_params["original_query"].lower()

    # Specific genre exclusion unless explicitly requested
    if not ("animated" in query_lower or "animation" in query_lower) and "Animation" in genres_names:
        logger.debug(f"Validation failed for {movie.get('title')}: Animated movie, not requested.")
        return False
    if not ("documentary" in query_lower) and "Documentary" in genres_names:
        logger.debug(f"Validation failed for {movie.get('title')}: Documentary, not requested.")
        return False

    # Decade validation (only apply if strict validation is requested)
    if is_strict_validation and query_params.get("decade"):
        decade_start, decade_end = query_params["decade"]
        if not (release_year and (decade_start <= release_year <= decade_end)):
            logger.debug(f"Validation failed for {movie.get('title')}: Year {release_year} outside {decade_start}-{decade_end}.")
            return False

    # Actor validation (only apply if strict validation is requested)
    if is_strict_validation and query_params.get("actor"):
        target_actor = query_params["actor"].lower()
        if target_actor not in [c.lower() for c in actors]:
            logger.debug(f"Validation failed for {movie.get('title')}: Actor '{target_actor}' not in cast.")
            return False

    # Specific genre keyword validation (only apply if strict validation is requested)
    if is_strict_validation:
        if "thriller" in query_lower and "Thriller" not in genres_names: return False
        if ("sci-fi" in query_lower or "space" in query_lower) and "Science Fiction" not in genres_names: return False
        if "action" in query_lower and "Action" not in genres_names: return False
        if "romance" in query_lower and "Romance" not in genres_names: return False
        if "war" in query_lower and "War" not in genres_names: return False

    logger.debug(f"Validation passed for {movie.get('title')}.")
    return True

def retrieve_relevant_chats(query, user_id, top_k=3):
    """Retrieve top-k relevant chats using cosine similarity."""
    start_time_rag = time.time()
    try:
        query_embedding_start = time.time()
        query_embedding = generate_embedding(query)
        logger.debug(f"Query embedding generation in RAG took {time.time() - query_embedding_start:.4f} seconds.")

        if query_embedding is None:
            logger.warning("Query embedding is None, returning empty chats for RAG.")
            return []

        chat_messages_ref = db.collection("chat_history").document(user_id).collection("messages")
        
        relevant_chats_with_scores = []
        for doc in chat_messages_ref.stream():
            chat_data = doc.to_dict()
            
            if "user_embedding" in chat_data and chat_data["user_embedding"] is not None:
                try:
                    user_embedding_arr = np.array(chat_data["user_embedding"])
                    if user_embedding_arr.shape == query_embedding.shape:
                        user_sim = 1 - cosine(query_embedding,_square_user_embedding_arr)
                        if user_sim > 0.6: # Threshold for relevance
                            relevant_chats_with_scores.append((user_sim, chat_data))
                    else:
                        logger.warning(f"Embedding dimension mismatch for chat ID {doc.id}. Skipping.")
                except ValueError as ve:
                    logger.error(f"Error converting user_embedding to numpy array for chat ID {doc.id}: {ve}. Data: {chat_data.get('user_embedding')}")
            else:
                logger.debug(f"Chat {doc.id} missing user_embedding or it is None. Skipping for RAG.")
        
        relevant_chats_with_scores.sort(key=lambda x: x[0], reverse=True) # Sort by similarity score
        
        retrieved_chats = [chat for score, chat in relevant_chats_with_scores[:top_k]]
        logger.info(f"Retrieved {len(retrieved_chats)} relevant chats for RAG from subcollection. Total RAG time: {time.time() - start_time_rag:.4f} seconds.")
        return retrieved_chats
    except Exception as e:
        logger.error(f"RAG retrieval failed for user {user_id}: {str(e)}", exc_info=True)
        return []

@app.route("/api/chat/recommend", methods=["POST", "OPTIONS"])
@limiter.limit("5000 per day;500 per minute", methods=["POST"]) # Apply limit to POST requests only
@limiter.limit("10000 per day;1000 per minute", methods=["OPTIONS"]) # Separate higher limit for OPTIONS
def recommend_movies():
    if request.method == "OPTIONS":
        logger.info("Handling OPTIONS request for /api/chat/recommend")
        return Response(
            status=200,
            headers={
                "Access-Control-Allow-Origin": "http://localhost:3000",
                "Access-Control-Allow-Methods": "POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization"
            }
        )

    request_start_time = time.time()
    try:
        # Parse request data
        try:
            data = request.get_json(force=True)
            logger.info(f"Received chat recommendation request: {json.dumps(data, indent=2)}")
        except Exception as e:
            logger.error(f"Invalid JSON payload: {str(e)}")
            return Response(
                json.dumps({"error": f"Invalid JSON payload: {str(e)}", "text_response": "Oops! It looks like I couldn't understand your request. Please try again!"}),
                status=400,
                mimetype="application/json"
            )

        user_id = data.get("user_id")
        query = data.get("query")
        watchlist_movies = data.get("watchlist_movies", [])
        watched_movies = data.get("watched_movies", [])
        
        # Ensure TMDB IDs are treated as strings if they are coming from Node.js (which might send them as numbers)
        for movie_list in [watchlist_movies, watched_movies]:
            for movie in movie_list:
                if 'tmdb_id' in movie and movie['tmdb_id'] is not None:
                    movie['tmdb_id'] = str(movie['tmdb_id'])

        if not user_id or not query:
            logger.error("Missing user_id or query for chat recommendations.")
            return Response(
                json.dumps({"error": "user_id and query are required", "text_response": "Hey there! To help me recommend movies, please make sure you're logged in and provide a clear query."}),
                status=400,
                mimetype="application/json"
            )

        # Parse query for decade, actor, and genres_some_genres
        original_query = query
        query_params = {"original_query": original_query}
        if "word war" in query.lower():
            query = query.replace("word war", "World War II") # Normalize for prompt
        
        decade_match = re.search(r"(\d{2}s)", query)
        decade = None
        if decade_match:
            decade_str = decade_match.group(1)
            decade_start = int(decade_str[:2] + "0")
            decade_end = decade_start + 9
            decade = (decade_start, decade_end)
            query_params["decade"] = decade

        actor_match = re.search(r"by\s+([A-Za-z\s]+)", query, re.IGNORECASE) or \
                      re.search(r"having\s+([A-Za-z\s]+)", query, re.IGNORECASE) or \
                      re.match(r"([A-Za-z\s]+)\s*movies", query, re.IGNORECASE)
        actor = actor_match.group(1).strip() if actor_match else None
        query_params["actor"] = actor
        
        # Combine existing movies from watchlist/watched to avoid recommending them
        existing_user_movies_tmdb_ids = {m['tmdb_id'] for m in watchlist_movies + watched_movies if m.get('tmdb_id')}
        existing_user_movies_titles_lower = {m['title'].lower() for m in watchlist_movies + watched_movies}

        # Format context for Gemini
        watchlist_str = ", ".join([f"{m['title']} ({m['year']})" for m in watchlist_movies])
        watched_str = ", ".join([f"{m['title']} ({m['year']}, rating: {m['rating']})" for m in watched_movies])

        # Fetch relevant chat history using RAG
        rag_start_time = time.time()
        relevant_chats = retrieve_relevant_chats(query, user_id, top_k=3)
        logger.debug(f"Total RAG processing time for request: {time.time() - rag_start_time:.4f} seconds.")

        if not relevant_chats:
            logger.info("No relevant chats found or RAG failed, proceeding without historical context.")

        # Prepare Gemini chat history format
        gemini_history = []
        for chat_entry in relevant_chats:
            user_msg = chat_entry.get("user")
            bot_recs = chat_entry.get("bot", [])
            bot_text = chat_entry.get("text_response", "Here are some movies.")
            
            if user_msg and bot_recs: # Only add if both parts are present for a full turn
                gemini_history.append({"role": "user", "parts": [user_msg]})
                # The model expects the JSON to be part of the text, not a separate object
                bot_response_content = f"{bot_text}\n```json\n{json.dumps({'recommendations': bot_recs}, ensure_ascii=False)}\n```"
                gemini_history.append({"role": "model", "parts": [bot_response_content]})
        
        logger.info(f"Gemini chat history prepared with {len(gemini_history)} entries. (Original chat entries: {len(relevant_chats)})")

        # Construct prompt
        prompt = CHAT_PROMPT.format(
            decade_start=decade[0] if decade else 'any year',
            decade_end=decade[1] if decade else 'any year'
        )
        prompt += f"\nUser's Query: {query}\n"
        prompt += f"User's Watchlist: {watchlist_str if watchlist_str else 'None'}\n"
        prompt += f"User's Watched Movies: {watched_str if watched_str else 'None'}\n"
        
        if existing_user_movies_titles_lower:
            prompt += f"DO NOT recommend any of these movies (already watched/watchlist): {', '.join(list(existing_user_movies_titles_lower))}\n"

        logger.info(f"Sending prompt to Gemini. History length: {len(gemini_history)}. Prompt length: {len(prompt)} characters.")

        # Call Gemini API
        gemini_recommendations_raw = []
        text_response = "I'm having a bit of trouble finding recommendations right now. Please give it another shot!"

        gemini_call_start_time = time.time()
        try:
            chat_session = model.start_chat(history=gemini_history)
            response = chat_session.send_message(prompt)
            logger.debug(f"Gemini API call took {time.time() - gemini_call_start_time:.4f} seconds.")
            logger.info(f"Gemini raw response received: {response.text[:500]}...")

            if hasattr(response, 'candidates') and response.candidates:
                finish_reason = getattr(response.candidates[0], 'finish_reason', 'unknown')
                logger.info(f"Gemini response finish_reason: {finish_reason}")
                if finish_reason == 'safety':
                    text_response = "Oops! My recommendation engine ran into a content restriction. Can you try a different query?"
                    return Response(json.dumps({"text_response": text_response, "recommendations": []}), status=200, mimetype="application/json")

            response_text = response.text
            response_data = {} # Initialize empty dict for response data

            # Attempt to parse as direct JSON first
            try:
                response_data = json.loads(response_text)
                gemini_recommendations_raw = response_data.get("recommendations", [])
                text_response = response_data.get("text_response", f"Here are some recommendations for '{original_query}'!")
                logger.info("Successfully parsed Gemini response as direct JSON.")
            except json.JSONDecodeError:
                # If direct JSON parsing fails, try to extract from markdown block
                json_match = re.search(r"```json\n(.*?)\ Monitor\n```", response_text, re.DOTALL)
                if json_match:
                    json_str = json_match.group(1).strip()
                    try:
                        response_data = json.loads(json_str)
                        gemini_recommendations_raw = response_data.get("recommendations", [])
                        text_response = response_data.get("text_response", f"Here are some recommendations for '{original_query}'!")
                        logger.info("Successfully parsed Gemini JSON from markdown block.")
                    except json.JSONDecodeError:
                        logger.error(f"Failed to decode JSON from markdown block: {json_str[:100]}...")
                        text_response = f"Hmm, I couldn't quite understand the recommendations from the AI. Could you try rephrasing your request for '{original_query}'?"
                        gemini_recommendations_raw = []
                else:
                    logger.warning("No JSON block found in Gemini response. Unable to parse recommendations.")
                    text_response = f"Hmm, I couldn't find a structured list of recommendations in the AI's response for '{original_query}'. Could you try rephrasing your request?"
                    gemini_recommendations_raw = []
        except (GoogleAPIError, RetryError) as e:
            logger.error(f"Gemini API call failed: {e}")
            text_response = f"Looks like my brain is taking a quick break! Please try asking for recommendations again in a moment."
            gemini_recommendations_raw = []
        except Exception as e:
            logger.error(f"Unexpected error during Gemini call or parsing: {e}", exc_info=True)
            text_response = f"Oh no! Something unexpected happened while I was trying to find movies for you. Could you try a different query or rephrase it?"
            gemini_recommendations_raw = []

        final_recommendations = []
        processed_tmdb_ids = set() # To prevent duplicates from different sources

        # Stage 1: Enrich and strictly validate Gemini's initial recommendations (aim for 5)
        # Process a larger pool from Gemini (e.g., up to 15)
        enrichment_validation_start_time = time.time()
        for rec_movie in gemini_recommendations_raw:
            if len(final_recommendations) >= 5: # We only need 5 final recommendations
                break 
            
            # Check if already processed or in user's existing lists
            if rec_movie.get('tmdb_id') in processed_tmdb_ids or \
               rec_movie.get('tmdb_id') in existing_user_movies_tmdb_ids:
                logger.debug(f"Skipping '{rec_movie.get('title')}' (ID: {rec_movie.get('tmdb_id')}) as it's already processed or in user's lists.")
                continue

            # Ensure the movie is enriched with TMDB data first
            if enrich_movie_with_tmdb(rec_movie):
                # Perform strict validation based on query params
                if validate_movie(rec_movie, query_params, is_strict_validation=True):
                    final_recommendations.append(rec_movie)
                    processed_tmdb_ids.add(rec_movie['tmdb_id'])
                else:
                    logger.debug(f"Gemini rec '{rec_movie.get('title')}' (ID: {rec_movie.get('tmdb_id')}) failed strict validation.")
            else:
                logger.warning(f"Failed to enrich Gemini recommendation '{rec_movie.get('title')}' with TMDB data for strict validation.")

        logger.debug(f"Stage 1 (Strict Validation) took {time.time() - enrichment_validation_start_time:.4f} seconds. Found {len(final_recommendations)} recommendations.")


        # Stage 2: If we still don't have 5, add more from Gemini's list with relaxed validation
        if len(final_recommendations) < 5:
            logger.info(f"Only {len(final_recommendations)} recommendations after strict validation. Trying relaxed validation from remaining Gemini suggestions.")
            stage2_start_time = time.time()
            for rec_movie in gemini_recommendations_raw: # Iterate through the original raw list again
                if len(final_recommendations) >= 5:
                    break

                # Only re-process if not already added/processed and not in user's lists
                if rec_movie.get('tmdb_id') in processed_tmdb_ids or \
                   rec_movie.get('tmdb_id') in existing_user_movies_tmdb_ids:
                    continue # Skip if already processed or in user's lists
                
                # Ensure it's enriched (might have been skipped if initial enrichment failed)
                if not rec_movie.get('tmdb_id'): # If tmdb_id is still missing, try enriching again
                    enrich_movie_with_tmdb(rec_movie) # Attempt enrichment again
                
                if rec_movie.get('tmdb_id') and \
                   validate_movie(rec_movie, query_params, is_strict_validation=False): # Relaxed validation
                    final_recommendations.append(rec_movie)
                    processed_tmdb_ids.add(rec_movie['tmdb_id'])
                    logger.debug(f"Added '{rec_movie.get('title')}' (ID: {rec_movie.get('tmdb_id')}) with relaxed validation.")
                else:
                    logger.debug(f"Gemini rec '{rec_movie.get('title')}' (ID: {rec_movie.get('tmdb_id')}) failed relaxed validation.")
            logger.debug(f"Stage 2 (Relaxed Validation) took {time.time() - stage2_start_time:.4f} seconds. Found {len(final_recommendations)} recommendations.")


        # Stage 3: If still less than 5, supplement with generic popular/top-rated movies
        if len(final_recommendations) < 5:
            logger.info(f"Still only {len(final_recommendations)} recommendations. Supplementing with popular/top-rated movies.")
            stage3_start_time = time.time()
            try:
                tmdb_popular_url = f"https://api.themoviedb.org/3/movie/popular?api_key={TMDB_API_KEY}"
                popular_response = requests.get(tmdb_popular_url)
                popular_response.raise_for_status()
                popular_movies_raw = popular_response.json().get("results", [])

                popular_movies_raw.sort(key=lambda x: (x.get("vote_average", 0), x.get("vote_count", 0)), reverse=True)

                for pop_movie_raw in popular_movies_raw:
                    if len(final_recommendations) >= 5:
                        break

                    temp_movie = {
                        "title": pop_movie_raw.get("title"),
                        "year": (pop_movie_raw.get("release_date", "") or "N/A").split("-")[0],
                        "description": pop_movie_raw.get("overview"),
                        "justification": "A popular, highly-rated movie.",
                        "tmdb_id": str(pop_movie_raw.get("id")), # Ensure ID is string
                        "poster_path": pop_movie_raw.get("poster_path"),
                        "vote_average": pop_movie_raw.get("vote_average", 0),
                        "vote_count": pop_movie_raw.get("vote_count", 0),
                        "genres_ids": pop_movie_raw.get("genre_ids", []),
                        "genres_names": [get_genre_name_from_id(gid) for gid in pop_movie_raw.get("genre_ids", [])]
                    }
                    
                    if temp_movie.get('tmdb_id') and \
                       temp_movie['tmdb_id'] not in existing_user_movies_tmdb_ids and \
                       temp_movie['tmdb_id'] not in processed_tmdb_ids:
                        
                        if validate_movie(temp_movie, query_params, is_strict_validation=False):
                            final_recommendations.append(temp_movie)
                            processed_tmdb_ids.add(temp_movie['tmdb_id'])
                            logger.debug(f"Added popular movie '{temp_movie.get('title')}' (ID: {temp_movie.get('tmdb_id')}) as fallback.")
                        else:
                            logger.debug(f"Popular movie '{temp_movie.get('title')}' (ID: {temp_movie.get('tmdb_id')}) failed fallback validation.")
                    else:
                        logger.debug(f"Popular movie '{temp_movie.get('title')}' (ID: {temp_movie.get('tmdb_id')}) is already processed/known or missing ID.")

            except requests.exceptions.RequestException as e:
                logger.error(f"Failed to fetch popular movies from TMDB for fallback: {e}")
            logger.debug(f"Stage 3 (Popular Fallback) took {time.time() - stage3_start_time:.4f} seconds. Found {len(final_recommendations)} recommendations.")


        # Final check: Ensure exactly 5 recommendations are returned, filling any remaining spots with placeholders if absolutely necessary
        while len(final_recommendations) < 5:
            logger.warning(f"Could not find enough valid recommendations. Adding placeholder for slot {len(final_recommendations) + 1}.")
            final_recommendations.append({
                "title": "No More Recommendations Found",
                "year": "N/A",
                "actors": [],
                "description": "We couldn't find more movies matching your specific request. Try a broader query!",
                "justification": "No further matches found for your query.",
                "poster_path": None, # Frontend will use fallback dummy image
                "tmdb_id": f"placeholder_{len(final_recommendations)}" # Unique ID for placeholders
            })
        
        # Ensure only the top 5 are returned, even if more were collected in intermediate steps
        final_recommendations = final_recommendations[:5]

        # Adjust text response based on final number of recommendations if it's less than ideal
        num_actual_recs = len([r for r in final_recommendations if r.get('title') != 'No More Recommendations Found'])
        if num_actual_recs < 5:
            if num_actual_recs == 0:
                text_response = f"Oh dear, I couldn't find any movies that perfectly match '{original_query}' right now. Perhaps try a different query or rephrase your request? I'm here to help!"
            else:
                text_response = f"I found {num_actual_recs} fantastic movies that closely match your request. It was a bit tricky to find more, but I hope these spark your interest! Feel free to ask for something else if you'd like."


        # Store chat history and embeddings in Firestore
        firestore_storage_start_time = time.time()
        try:
            chat_messages_ref = db.collection("chat_history").document(user_id).collection("messages")
            user_embedding = generate_embedding(query)
            # Only embed bot recommendations, not the whole response text
            bot_embedding_content = json.dumps(final_recommendations, ensure_ascii=False) if final_recommendations else ""
            bot_embedding = generate_embedding(bot_embedding_content)

            chat_data = {
                "user": original_query,
                "bot": final_recommendations,
                "text_response": text_response,
                "timestamp": firestore.SERVER_TIMESTAMP
            }
            if user_embedding is not None:
                chat_data["user_embedding"] = user_embedding.tolist()
            if bot_embedding is not None:
                chat_data["bot_embedding"] = bot_embedding.tolist()
            
            chat_messages_ref.add(chat_data)
            logger.info(f"Successfully stored chat history and embeddings in Firestore. Time: {time.time() - firestore_storage_start_time:.4f} seconds.")
        except Exception as fb_e:
            logger.error(f"Firebase chat history storage error: {str(fb_e)}", exc_info=True)
            # Fallback to not storing embeddings if there's an issue
            try:
                chat_messages_ref.add({"user": original_query, "bot": final_recommendations, "text_response": text_response, "timestamp": firestore.SERVER_TIMESTAMP})
                logger.info("Stored chat history without embeddings due to error.")
            except Exception as final_fb_e:
                logger.error(f"Final Firebase chat history storage fallback failed: {final_fb_e}", exc_info=True)

        logger.info(f"Returning chat recommendations ({len(final_recommendations)}): {json.dumps(final_recommendations[:5], indent=2)}...")
        logger.info(f"Total request processing time: {time.time() - request_start_time:.4f} seconds.")
        return Response(
            json.dumps({"text_response": text_response, "recommendations": final_recommendations[:5]}), # Ensure only 5 are returned
            status=200,
            mimetype="application/json",
            headers={
                "Access-Control-Allow-Origin": "http://localhost:3000",
                "Access-Control-Allow-Methods": "POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization"
            }
        )

    except Exception as e:
        logger.error(f"Server error in chat/recommend: {str(e)}", exc_info=True) # Log full traceback
        return Response(
            json.dumps({"error": f"Failed to generate recommendations: {str(e)}", "text_response": "Oh no! My systems are a bit overwhelmed right now. Please try again in a little while!"}),
            status=500,
            mimetype="application/json",
            headers={
                "Access-Control-Allow-Origin": "http://localhost:3000",
                "Access-Control-Allow-Methods": "POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization"
            }
        )

@app.route("/favicon.ico")
def favicon():
    return "", 204

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)