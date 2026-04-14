# ============================================================
# TASK 2: RAG DATABASE FOR PICO-8 CODE GENERATION
# ============================================================
# What is RAG?
#   RAG = Retrieval Augmented Generation
#   Simple idea:
#     1. Store your data in a searchable database
#     2. When someone asks a question, FIND the most relevant data
#     3. Give that data + the question to an AI to generate an answer
#
# In our case:
#     Question  = "make me a platformer game"
#     Find      = similar Pico-8 games from our scraped CSV
#     Generate  = Pico-8 game code based on those examples
# ============================================================

# HOW TO RUN:
#   Step 1 - build the database:   python task2_rag.py --build
#   Step 2 - ask questions:        python task2_rag.py --query
#   Or both at once:               python task2_rag.py --build --query

import argparse       # reads command-line flags like --build, --query
import os             # checks if files/folders exist
import sys            # lets us exit the program cleanly
import re             # text pattern matching
import pandas as pd   # reads our CSV file

# ChromaDB = a simple local database that can search by meaning
# (not just exact words — it understands similarity)
import chromadb
from chromadb.utils import embedding_functions

# ============================================================
# SETTINGS
# ============================================================
CSV_FILE        = "pico8_games.csv"   # output from task1
CHROMA_DB_DIR   = "chroma_db"         # folder where DB is saved
COLLECTION_NAME = "pico8_games"       # name of our table in the DB

# This is the AI model that converts text into numbers (vectors)
# so ChromaDB can compare them. Runs locally, no internet needed.
EMBED_MODEL = "all-MiniLM-L6-v2"

# LLM = the AI that actually writes the code
# Set environment variable to use Claude or GPT:
#   Windows:  set LLM_BACKEND=anthropic
#   Mac/Linux: export LLM_BACKEND=anthropic
LLM_BACKEND       = os.getenv("LLM_BACKEND", "local")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")

N_RESULTS = 5   # how many similar games to look up per query


# ============================================================
# PART A: BUILD THE DATABASE
# ============================================================
# We read all 100 games from the CSV and store them in ChromaDB.
# ChromaDB converts each game description into a vector (a list
# of numbers that represent the meaning of the text).
# Later, when someone searches, we find games with similar vectors.

def build_database():
    # Check that the CSV exists
    if not os.path.exists(CSV_FILE):
        print(f"ERROR: '{CSV_FILE}' not found. Run task1_scraper.py first.")
        sys.exit(1)

    print(f"Reading {CSV_FILE} ...")
    df = pd.read_csv(CSV_FILE).fillna("")    # fillna replaces empty cells with ""
    print(f"Loaded {len(df)} games.\n")

    # Create (or open) the ChromaDB database on disk
    print(f"Setting up ChromaDB in '{CHROMA_DB_DIR}' ...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

    # This is the function that converts text → numbers
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )

    # Delete old collection if it exists, so we start fresh
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass   # it's fine if it didn't exist yet

    # Create a new collection (like a table in a regular database)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"}   # cosine = measure similarity by angle
    )

    # Add each game to the collection
    print("Adding games to the database...")
    for i, row in df.iterrows():

        # This is the TEXT that gets converted to a vector.
        # We combine the most useful fields so the search is meaningful.
        document_text = (
            f"Game: {row['name']}\n"
            f"Author: {row['author']}\n"
            f"Description: {row['description']}\n"
            f"Likes: {row['like_count']}"
        )

        # Metadata = extra info we store alongside the vector
        # (ChromaDB returns this when we search)
        metadata = {
            "name":          str(row["name"])[:200],
            "author":        str(row["author"])[:100],
            "artwork_url":   str(row["artwork_url"])[:300],
            "game_code":     str(row["game_code"])[:300],
            "license":       str(row["license"])[:100],
            "like_count":    str(row["like_count"]),
            "description":   str(row["description"])[:500],
            "top5_comments": str(row["top5_comments"])[:500],
            "source_url":    str(row.get("source_url", ""))[:300],
        }

        collection.add(
            documents=[document_text],
            metadatas=[metadata],
            ids=[f"game_{i}"]          # unique ID for each entry
        )

        if (i + 1) % 10 == 0:
            print(f"  Added {i+1}/{len(df)} games...")

    print(f"\nDatabase built! Contains {collection.count()} games.")
    return client, collection


# ============================================================
# PART B: LOAD AN EXISTING DATABASE
# ============================================================

def load_database():
    if not os.path.exists(CHROMA_DB_DIR):
        print("ERROR: Database not found. Run with --build first.")
        sys.exit(1)

    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn
    )
    print(f"Loaded database with {collection.count()} games.\n")
    return client, collection


# ============================================================
# PART C: SEARCH THE DATABASE
# ============================================================
# Given a user's text query (e.g. "space shooter"),
# find the N most similar games in the database.

def search(collection, query):
    results = collection.query(
        query_texts=[query],                       # what we're searching for
        n_results=min(N_RESULTS, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    return results


# ============================================================
# PART D: GENERATE PICO-8 CODE
# ============================================================
# We pass the similar games as "context" to an AI,
# and ask it to write new Pico-8 code based on our query.

# This is a description of what Pico-8 is, given to the AI
SYSTEM_PROMPT = """You are a Pico-8 fantasy console game developer.
Pico-8 uses Lua with these limits:
- Screen: 128x128 pixels, 16 colours
- Max 8192 tokens of code
- Functions: btn(), spr(), map(), print(), pset(), cls(), etc.

Always output a complete cartridge like this:
pico-8 cartridge // http://www.pico-8.com
version 16
__lua__
function _init() end
function _update() end
function _draw() end
__gfx__
"""

def generate_code(query, results):
    # Format the retrieved games into a text block
    context_lines = []
    for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
        similarity = round((1 - dist) * 100, 1)
        context_lines.append(
            f"- {meta['name']} by {meta['author']} "
            f"(similarity: {similarity}%): {meta['description'][:150]}"
        )
    context = "\n".join(context_lines)

    if LLM_BACKEND == "anthropic" and ANTHROPIC_API_KEY:
        return _generate_anthropic(query, context)
    elif LLM_BACKEND == "openai" and OPENAI_API_KEY:
        return _generate_openai(query, context)
    else:
        return _generate_template(query, context)


def _generate_anthropic(query, context):
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    msg = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content":
            f"Similar games for reference:\n{context}\n\nMake a Pico-8 game: {query}"
        }]
    )
    return msg.content[0].text


def _generate_openai(query, context):
    import openai
    openai.api_key = OPENAI_API_KEY
    resp = openai.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content":
                f"Similar games:\n{context}\n\nMake a Pico-8 game: {query}"
            }
        ],
        max_tokens=2048
    )
    return resp.choices[0].message.content


def _generate_template(query, context):
    # No API key? We return a ready-to-run starter cartridge.
    # It's a complete working game — a simple space shooter.
    return f"""pico-8 cartridge // http://www.pico-8.com
version 16
__lua__

-- =============================================
-- GENERATED FOR: {query[:60]}
--
-- SIMILAR GAMES FOUND IN DATABASE:
{chr(10).join('-- ' + line for line in context.splitlines()[:5])}
-- =============================================

-- GAME STATE
score = 0
lives = 3
state = "title"   -- can be: "title", "play", "gameover"

-- PLAYER (a simple table storing position and speed)
player = {{ x=60, y=100, speed=2, sprite=1 }}

-- LISTS of enemies and bullets on screen
enemies = {{}}
bullets = {{}}

-- _init() runs once at the start
function _init()
  score   = 0
  lives   = 3
  state   = "title"
  enemies = {{}}
  bullets = {{}}
end

-- _update() runs 30 times per second — game logic goes here
function _update()
  if state == "title" then
    if btn(4) then state = "play" end   -- press X to start

  elseif state == "play" then
    move_player()
    move_enemies()
    move_bullets()
    check_hits()
    spawn_enemy()

  elseif state == "gameover" then
    if btn(4) then _init() end          -- press X to restart
  end
end

-- _draw() runs 30 times per second — drawing goes here
function _draw()
  cls(0)   -- clear screen to black

  if state == "title"    then draw_title()    end
  if state == "play"     then draw_game()     end
  if state == "gameover" then draw_gameover() end
end

-- =============================================
-- PLAYER MOVEMENT
-- =============================================
function move_player()
  -- btn(0)=left  btn(1)=right  btn(2)=up  btn(3)=down
  if btn(0) and player.x > 0   then player.x -= player.speed end
  if btn(1) and player.x < 120 then player.x += player.speed end
  if btn(2) and player.y > 0   then player.y -= player.speed end
  if btn(3) and player.y < 120 then player.y += player.speed end

  -- btn(4) = X button: shoot a bullet
  if btnp(4) then
    add(bullets, {{ x=player.x+3, y=player.y-4 }})
  end
end

-- =============================================
-- ENEMIES
-- =============================================
function spawn_enemy()
  -- rnd(1) gives a random number 0.0–1.0
  -- we spawn a new enemy roughly every 2 seconds
  if rnd(1) < 0.02 then
    add(enemies, {{ x=rnd(112), y=-8, speed=0.8+rnd(1) }})
  end
end

function move_enemies()
  for e in all(enemies) do
    e.y += e.speed             -- move down
    if e.y > 132 then
      del(enemies, e)          -- remove if off screen
    end
  end
end

-- =============================================
-- BULLETS
-- =============================================
function move_bullets()
  for b in all(bullets) do
    b.y -= 4                   -- move up fast
    if b.y < -4 then
      del(bullets, b)          -- remove if off screen
    end
  end
end

-- =============================================
-- COLLISION DETECTION (AABB = box vs box)
-- =============================================
function boxes_overlap(ax,ay,aw,ah, bx,by,bw,bh)
  return ax < bx+bw and ax+aw > bx
     and ay < by+bh and ay+ah > by
end

function check_hits()
  -- bullet hits enemy?
  for b in all(bullets) do
    for e in all(enemies) do
      if boxes_overlap(b.x,b.y,2,4, e.x,e.y,8,8) then
        del(bullets, b)
        del(enemies, e)
        score += 10
      end
    end
  end
  -- enemy hits player?
  for e in all(enemies) do
    if boxes_overlap(player.x,player.y,8,8, e.x,e.y,8,8) then
      del(enemies, e)
      lives -= 1
      if lives <= 0 then state = "gameover" end
    end
  end
end

-- =============================================
-- DRAWING FUNCTIONS
-- =============================================
function draw_title()
  print("pico-8 shooter",  30, 40, 7)
  print("press x to play", 24, 60, 6)
end

function draw_game()
  spr(player.sprite, player.x, player.y)  -- draw player sprite

  for e in all(enemies) do
    spr(2, e.x, e.y)           -- draw enemy sprite
  end

  for b in all(bullets) do
    pset(b.x, b.y,   7)        -- draw bullet (2 pixels tall)
    pset(b.x, b.y+1, 7)
  end

  -- HUD (heads-up display)
  print("score:"..score, 2,  2, 7)
  print("lives:"..lives, 80, 2, 8)
end

function draw_gameover()
  print("game over",    42, 50, 8)
  print("score:"..score, 40, 64, 7)
  print("press x",       38, 80, 6)
end

__gfx__
00700700000000000000000000000000
07777700000000000000000000000000
77777777000000000000000000000000
07070700000000000000000000000000
00000000088888000000000000000000
00000000808808000000000000000000
00000000088888000000000000000000
00000000000000000000000000000000
"""


# ============================================================
# PART E: INTERACTIVE QUERY LOOP
# ============================================================
# This is the chatbot-style interface where the user types
# a game idea and gets back Pico-8 code.

def query_loop(collection):
    print("=" * 50)
    print("  Pico-8 RAG Code Generator")
    print("  Describe a game → get Pico-8 code!")
    print("  Type 'quit' to exit")
    print("=" * 50)

    while True:
        try:
            user_input = input("\nWhat kind of game? > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            break

        # 1. Search the database for similar games
        print(f"\nSearching for games similar to: '{user_input}'")
        results = search(collection, user_input)

        # Show what we found
        print("Most similar games found:")
        for i, (meta, dist) in enumerate(
            zip(results["metadatas"][0], results["distances"][0]), 1
        ):
            sim = round((1 - dist) * 100, 1)
            print(f"  {i}. {meta['name']} by {meta['author']} — {sim}% similar")

        # 2. Generate Pico-8 code using those games as reference
        print("\nGenerating Pico-8 code...")
        code = generate_code(user_input, results)

        # 3. Save the code to a .p8 file
        safe_name = re.sub(r"[^a-z0-9]+", "_", user_input.lower())[:30]
        filename  = f"generated_{safe_name}.p8"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(code)

        # Show a preview
        print("\n" + "=" * 50)
        print(code[:600])
        if len(code) > 600:
            print("... (see the saved file for full code)")
        print("=" * 50)
        print(f"Saved to: {filename}")
        print("(Open this .p8 file in the Pico-8 app to play!)")


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Pico-8 RAG System")
    parser.add_argument("--build", action="store_true", help="Build the database from CSV")
    parser.add_argument("--query", action="store_true", help="Start the query interface")
    args = parser.parse_args()

    if not args.build and not args.query:
        print("Usage:")
        print("  python task2_rag.py --build          # build database")
        print("  python task2_rag.py --query          # ask questions")
        print("  python task2_rag.py --build --query  # do both")
        sys.exit(0)

    if args.build:
        client, collection = build_database()
    else:
        client, collection = load_database()

    if args.query:
        query_loop(collection)


if __name__ == "__main__":
    main()