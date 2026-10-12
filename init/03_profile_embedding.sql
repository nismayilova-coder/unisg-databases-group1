-- One combined text per profile (field + skills + research interests +
-- enriched bio) and its embedding, so the vector reflects the whole profile
-- and not only the free-text bio.
ALTER TABLE users
    ADD COLUMN IF NOT EXISTS profile_text TEXT,
    ADD COLUMN IF NOT EXISTS profile_embedding vector(384);
