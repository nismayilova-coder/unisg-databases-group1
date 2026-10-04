CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    about TEXT NOT NULL,
    field TEXT NOT NULL,
    skills TEXT[] NOT NULL DEFAULT '{}',
    embedding vector(384)
);
