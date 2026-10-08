-- Columns added by the Claude enrichment step (profiles_enriched.json).
-- `about` / `embedding` keep the original template bio so search results can
-- be compared against `enriched_about` / `enriched_embedding`.
ALTER TABLE users
    ADD COLUMN IF NOT EXISTS age INTEGER,
    ADD COLUMN IF NOT EXISTS gender TEXT,
    ADD COLUMN IF NOT EXISTS home_country TEXT,
    ADD COLUMN IF NOT EXISTS home_city TEXT,
    ADD COLUMN IF NOT EXISTS degree_level TEXT,
    ADD COLUMN IF NOT EXISTS year_of_study INTEGER,
    ADD COLUMN IF NOT EXISTS languages TEXT[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS research_interests TEXT[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS career_goal TEXT,
    ADD COLUMN IF NOT EXISTS hobbies TEXT[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS work_experience TEXT,
    ADD COLUMN IF NOT EXISTS enriched_about TEXT,
    ADD COLUMN IF NOT EXISTS enriched_embedding vector(384);
