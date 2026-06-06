-- SENTINEL Database Schema
-- Run this once to set up the database:
-- mysql -u root -p < schema.sql

CREATE DATABASE IF NOT EXISTS surveillance;
USE surveillance;

CREATE TABLE IF NOT EXISTS users (
    id       INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(100) UNIQUE NOT NULL,
    password VARCHAR(255) NOT NULL,
    created  DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS logs (
    id         INT AUTO_INCREMENT PRIMARY KEY,
    name       VARCHAR(100),
    age        VARCHAR(10),
    gender     VARCHAR(10),
    camera     VARCHAR(20),
    image_path VARCHAR(255) DEFAULT '',
    timestamp  DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_name      (name),
    INDEX idx_timestamp (timestamp)
);
