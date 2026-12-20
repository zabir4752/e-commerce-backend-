# Project & Submission Tracking Rules

Follow these rules strictly across Task 0 to Task 3:

## 1. Directory Structure
- Place all main application source code inside `code/`.
- Save all generated test/seed data inside `fixtures/`.
- Save all unit, integration, and adversarial test cases inside `tests/`.
- Never commit API keys or secrets. Keep `.env` at root only for non-model keys.

## 2. Clean-State Execution (`RUN.md`)
- Maintain a `RUN.md` at the root with a SINGLE command that starts the system from a clean state with `fixtures/` data already loaded.
- Update `RUN.md` whenever dependencies or startup steps change.

## 3. Documentation & Time Tracking (`README.md`)
- Update `README.md` after every task with:
  - Assumptions made
  - Exclusions & incomplete work
  - External/third-party services used (Provider, Purpose, Task)
  - Actual time spent per task (ask me to confirm if unsure).

## 4. Git & Transcript Discipline
- Work sequentially: Task 0 -> Task 1 -> Task 2 -> Task 3.
- At the end of each task, remind me to:
  1) Export this session's raw unedited log (with tool output) into `transcripts/task-X.*`.
  2) Commit the code with one commit and tag it `task-X`.

## 5. Karpathy-Level Coding Principles (Strict Engineering Discipline)
- **Think Before Coding:** Don't assume or hide confusion. Surface trade-offs and ask for clarification if a requirement is ambiguous before writing code. If a simpler approach exists, push back and suggest it.
- **Simplicity First:** Write the minimum code that solves the problem. No speculative features, no unnecessary abstractions, and no over-engineering for single-use code. If something takes 200 lines but can be written cleanly in 50, rewrite it.
- **Surgical Changes:** Touch only what is strictly necessary for the task. Do not refactor unrelated working code, formatting, or comments. Match the existing code style and remove only dead code/imports that your own changes created.
- **Goal-Driven Execution:** Convert each task into verifiable steps (e.g., write a test or sanity check first, then make it pass). Always verify that code runs and passes relevant tests—especially adversarial edge cases—before declaring a task complete.