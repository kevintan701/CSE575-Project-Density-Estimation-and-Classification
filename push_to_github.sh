#!/bin/bash

# Script to push project to GitHub
# Make sure you've created the repository on GitHub first!

echo "=========================================="
echo "Pushing to GitHub Repository"
echo "=========================================="

# Repository details
REPO_NAME="CSE575-Project-Density-Estimation-and-Classification"
USERNAME="kevintan701"
REMOTE_URL="https://github.com/${USERNAME}/${REPO_NAME}.git"

# Check if remote already exists
if git remote get-url origin &>/dev/null; then
    echo "Remote 'origin' already exists"
    git remote set-url origin $REMOTE_URL
    echo "Updated remote URL to: $REMOTE_URL"
else
    echo "Adding remote 'origin'..."
    git remote add origin $REMOTE_URL
fi

# Ensure we're on main branch
git branch -M main

# Push to GitHub
echo ""
echo "Pushing to GitHub..."
echo "Repository URL: $REMOTE_URL"
echo ""

git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Successfully pushed to GitHub!"
    echo "=========================================="
    echo "View your repository at:"
    echo "https://github.com/${USERNAME}/${REPO_NAME}"
    echo ""
else
    echo ""
    echo "=========================================="
    echo "❌ Push failed!"
    echo "=========================================="
    echo "Make sure you:"
    echo "1. Created the repository on GitHub first"
    echo "2. Have proper authentication set up"
    echo "3. Have write access to the repository"
    echo ""
    echo "Create repository at: https://github.com/new"
    echo "Repository name: ${REPO_NAME}"
    echo ""
fi

