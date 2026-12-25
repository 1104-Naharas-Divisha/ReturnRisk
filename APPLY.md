# ReturnRisk combined release

This is the complete Streamlit project. All earlier fixes are included. No separate patch is needed.

## Existing installation

1. Stop Streamlit. Extract this archive to a new folder and keep your original project as a backup.
2. To update the existing project, copy the new chatbot.py and engine.py into the folder containing app.py. Copy all test_*.py files there too. Merge any local edits to these files before replacing them. Keep your existing .env, virtual environment and database settings.
3. In the existing project environment, run the following commands.

```powershell
python -m pytest -q
python -m streamlit run app.py
```

Start a new conversation so that the app uses fresh session state. For a new installation, follow README.md instead.

## What the combined version does

- Comparing retailers keeps the purchase or scenario you were discussing active.
- ReturnRisk asks for a missing purchase date. If a policy date range is unclear after you supply the date, it reports that uncertainty.
- “What was my original purchase?” summarizes the actual transaction and brings it back into focus.
- Opening the package leaves the usage condition separate. A rule requiring unopened packaging cannot establish a deadline for an opened item.
- A third-party seller changes the policy lookup. ReturnRisk asks for the seller or partner program if it cannot verify an applicable marketplace rule.

Consecutive what-if questions build on each other. Use “Back to my actual purchase” between unrelated scenarios.

## Regression checks

The combined conversation test in test_combined.py uses scripted retailer evidence. It checks the comparison, uncertain holiday wording, follow-up date, recap, opened packaging, seller change and restoration of the actual purchase in a single conversation. It does not call live APIs.
