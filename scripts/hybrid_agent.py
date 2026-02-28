"""
Text-to-SQL Agent
===================================================
Uses LangChain and Ollama to dispatch semantic queries directly 
to a DuckDB data warehouse via SQL.
"""

import os
import re
import duckdb
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# ── 1. Database Setup ──────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
db_file = os.path.join(SCRIPT_DIR, "..", "db", "sales.duckdb")
csv_path = "/Users/umeshshetty/REPO/rag_test/CustomerSales_20250219.csv"

if not os.path.exists(db_file):
    print("Initial startup: Creating DuckDB data warehouse from CSV...")
    _conn = duckdb.connect(db_file)
    _conn.execute(f"CREATE TABLE sales AS SELECT * FROM read_csv_auto('{csv_path}')")
    _conn.close()
    print("DuckDB warehouse created!")

conn = duckdb.connect(db_file, read_only=True)

# ── 2. LLM Setup ──────────────────────────────────────────────────
llm = ChatOllama(model="gpt-oss:20b", temperature=0)

# ── 3. Text-to-SQL Chain (LLM outputs raw SQL only) ──────────────

SQL_SYSTEM_PROMPT = """You are a DuckDB SQL expert. Given a user question, output ONLY the raw SQL query. No explanation, no markdown, no code fences — just the SQL.

DATABASE SCHEMA (one table called "sales", 6.4 million rows):
  email_id          VARCHAR     -- customer email
  customer_code     VARCHAR     -- customer ID, e.g. 'RM0000000352'. Codes starting with RM are ALWAYS customer_code, NEVER email_id!
  Order_no          VARCHAR     -- order number, e.g. 'SR07600445415'. Codes starting with SR are ALWAYS Order_no!
  Order_date        TIMESTAMP   -- e.g. '2023-01-16T13:05:16Z'
  currency          VARCHAR     -- e.g. 'SGD'
  sub_total         DOUBLE
  tax               DOUBLE
  total             DOUBLE
  sku               BIGINT      -- numeric product ID (NOT a text field!)
  description       VARCHAR     -- product name, e.g. 'TIGER BEER LAGER CAN 30X323ML'
  quantity          DOUBLE
  promotion_id      VARCHAR
  transaction_channel VARCHAR
  store_code        VARCHAR
  discount_amount   DOUBLE
  "Postal Delivery Code" VARCHAR
  H1                VARCHAR     -- category level 1
  H2                VARCHAR     -- category level 2
  H3                VARCHAR     -- category level 3
  Brand             VARCHAR     -- e.g. 'TIGER', 'REDMAN'
  "PROMOTION CODE"  VARCHAR
  "PROMOTION NAME"  VARCHAR
  "VOUCHER DISCOUNT" DOUBLE
  "PROMOTION DISCOUNT" DOUBLE

RULES:
1. ALWAYS use single quotes for string literals: WHERE description ILIKE '%tiger beer%'
2. Use ILIKE for case-insensitive text search on description or Brand
3. sku is BIGINT — never search text in sku
4. For product names, search the "description" column
5. Columns with spaces MUST be double-quoted: "Postal Delivery Code", "PROMOTION NAME"
6. LIMIT results to 20 rows max for SELECT * queries
7. Output ONLY the SQL query, nothing else
8. NEVER abbreviate or rename columns. Use EXACT column names from the schema above. Do NOT hallucinate columns like "tier", "segment", or "rfm" that do not exist.
9. For "top N" or "highest" questions, use: SELECT col, AGG(val) FROM sales GROUP BY col ORDER BY AGG(val) DESC LIMIT N
10. Example with spaced columns: SELECT "Postal Delivery Code", AVG(total) AS avg_order FROM sales GROUP BY "Postal Delivery Code" ORDER BY avg_order DESC LIMIT 10
11. Subqueries used in HAVING or WHERE comparisons MUST return exactly ONE row. Wrap with AVG(), SUM(), or MAX() to ensure a scalar result.
12. Keep queries SIMPLE. Prefer ORDER BY + LIMIT over complex nested subqueries.
13. EVERY SELECT must have a FROM sales clause. Never forget FROM sales.
14. For day-of-week analysis use: SELECT EXTRACT(DOW FROM Order_date) AS day_of_week, SUM(total) AS revenue FROM sales GROUP BY day_of_week ORDER BY revenue DESC
15. For retention/overlap (customers in year X AND year Y): SELECT COUNT(DISTINCT customer_code) FROM sales WHERE EXTRACT(YEAR FROM Order_date)=2022 AND customer_code IN (SELECT DISTINCT customer_code FROM sales WHERE EXTRACT(YEAR FROM Order_date)=2024)
16. For year-over-year comparison: use EXTRACT(YEAR FROM Order_date) and GROUP BY year
17. For month-over-month trends: SELECT EXTRACT(MONTH FROM Order_date) AS month, SUM(total) AS revenue FROM sales WHERE EXTRACT(YEAR FROM Order_date)=2024 GROUP BY month ORDER BY month
18. NEVER use STRFTIME(). ALWAYS use EXTRACT() for date parts. Examples: EXTRACT(YEAR FROM Order_date), EXTRACT(MONTH FROM Order_date), EXTRACT(DOW FROM Order_date), EXTRACT(HOUR FROM Order_date).
19. For month-over-month GROWTH RATE: WITH monthly AS (SELECT EXTRACT(MONTH FROM Order_date) AS m, SUM(total) AS rev FROM sales WHERE EXTRACT(YEAR FROM Order_date)=2024 GROUP BY m) SELECT m, rev, LAG(rev) OVER (ORDER BY m) AS prev, ROUND(100.0*(rev - LAG(rev) OVER (ORDER BY m)) / LAG(rev) OVER (ORDER BY m), 2) AS growth_pct FROM monthly ORDER BY m
20. CRITICAL: Values starting with 'RM' (like RM0000000352) are ALWAYS customer_code. Values starting with 'SR' are ALWAYS Order_no. NEVER search these in email_id. Example: WHERE customer_code = 'RM0000000352'
21. For RFM or Tier questions (e.g. "Champions", "At Risk"): There is NO "tier" column. You MUST calculate it using a CTE. Example for Champions (freq > 5) vs At Risk (freq < 2): WITH customer_freq AS (SELECT customer_code, COUNT(DISTINCT Order_no) as freq FROM sales GROUP BY customer_code), assigned_tiers AS (SELECT customer_code, CASE WHEN freq >= 5 THEN 'Champions' WHEN freq <= 2 THEN 'At Risk' ELSE 'Average' END AS tier FROM customer_freq) SELECT ... FROM sales JOIN assigned_tiers USING (customer_code)"""

def _sanitize_sql(raw_sql: str) -> str:
    """Clean up common LLM SQL formatting issues."""
    raw_sql = re.sub(r'^```\w*\n?', '', raw_sql)
    raw_sql = re.sub(r'\n?```$', '', raw_sql)
    raw_sql = raw_sql.strip()
    raw_sql = re.sub(r'[\u2018\u2019\u201c\u201d`]', "'", raw_sql)
    raw_sql = raw_sql.replace("\\%", "%")
    raw_sql = re.sub(r"(?i)(LIKE|ILIKE)\s*%([^%']+)%", r"\1 '%\2%'", raw_sql)
    return raw_sql

def run_sql_query(question: str) -> tuple[str, str]:
    """Ask the LLM for raw SQL, sanitize it, execute it. Retries up to 3 times on error."""
    
    messages = [
        SystemMessage(content=SQL_SYSTEM_PROMPT),
        HumanMessage(content=question)
    ]
    
    for attempt in range(3):  # Try up to 3 times with error feedback
        response = llm.invoke(messages)
        raw_sql = _sanitize_sql(response.content)
        
        print(f"\n[SQL Chain] Attempt {attempt+1} — SQL: {raw_sql}")
        
        try:
            result_df = conn.execute(raw_sql).df()
            if result_df.empty:
                return "The query executed successfully but returned 0 rows. The search term may not exist in the database, or the filter is too specific. Try broadening the search.", raw_sql
            if len(result_df) > 15:
                data = f"Found {len(result_df)} rows. Showing top 15:\n{result_df.head(15).to_string()}"
            else:
                data = result_df.to_string()
            return data, raw_sql
        except Exception as e:
            error_msg = str(e)
            print(f"[SQL Chain] Error: {error_msg}")
            if attempt < 2:
                # Build smarter error feedback
                hint = ""
                if "GROUP BY" in error_msg and "aggregate" in error_msg.lower():
                    hint = "\nHINT: You cannot use window functions (LAG, LEAD, etc.) with GROUP BY directly. Use a CTE first: WITH monthly AS (SELECT ... GROUP BY ...) SELECT *, LAG(col) OVER (...) FROM monthly"
                if "STRFTIME" in error_msg or "strftime" in error_msg:
                    hint = "\nHINT: Do NOT use STRFTIME. Use EXTRACT() instead: EXTRACT(YEAR FROM Order_date), EXTRACT(MONTH FROM Order_date)"
                if "not found" in error_msg.lower() and "FROM clause" in error_msg:
                    hint = "\nHINT: Make sure every SELECT has FROM sales. Use exact column names from the schema. DO NOT make up columns like 'tier' or 'rfm'."
                if "Binder Error: Referenced column" in error_msg:
                    hint = f"\nHINT: The column you tried to use does not exist in the schema. Please ONLY use exact columns from the provided list."
                    
                messages.append(response)
                messages.append(HumanMessage(content=f"That SQL failed with this error: {error_msg}{hint}\nPlease fix the query. Output ONLY the corrected SQL."))
            else:
                return f"SQL execution error: {error_msg}", raw_sql

# ── 4. Answer Synthesis ───────────────────────────────────────────

def synthesize_answer(question: str, raw_data: str) -> str:
    """Have the LLM turn raw data into a clean English answer."""
    response = llm.invoke([
        SystemMessage(content="You are a helpful retail data analyst. Given the user's question and raw database results, provide a clear, concise summary answer. Use bullet points or tables if helpful. CRITICAL RULE: NEVER start your answer with phrases like 'Based on the raw data', 'According to the data provided', or 'Here is a summary'. Just give the answer directly. Do NOT output any SQL or code."),
        HumanMessage(content=f"User question: {question}\n\nDatabase results:\n{raw_data}")
    ])
    return response.content

# ── 5. Main Pipeline ─────────────────────────────────────────────

def query_agent(user_input: str) -> tuple[str, str]:
    """Main entry point. Returns (answer, thought_process)."""
    
    thoughts = "📍 Route: SQL Data Warehouse\n"
    
    # Text-to-SQL chain
    raw_data, generated_sql = run_sql_query(user_input)
    thoughts += f"📝 Generated SQL:\n{generated_sql}\n"
    
    # Check if it was an error
    if raw_data.startswith("SQL execution error"):
        thoughts += f"❌ {raw_data}\n"
        answer = f"I encountered a database error. The SQL I generated was:\n`{generated_sql}`\n\nError: {raw_data}"
    else:
        answer = synthesize_answer(user_input, raw_data)
    
    return answer, thoughts

# ── 6. CLI ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        question = sys.argv[1]
        ans, thought = query_agent(question)
        print("\n--- PROCESS & THOUGHTS ---")
        print(thought)
        print("\n--- FINAL ANSWER ---")
        print(ans)
    else:
        print("Usage: python hybrid_agent.py 'Your question'")
