"""
Deploy script for the Churn Prediction Demo.
Orchestrates: data generation, feature engineering, model training, and Streamlit deployment.

Usage:
    python3 deploy.py --step all        # Run everything
    python3 deploy.py --step data       # Only regenerate data
    python3 deploy.py --step streamlit  # Only deploy/redeploy Streamlit app
"""
import argparse
import subprocess
import sys


def run_sql_file(filepath):
    """Execute a SQL file via SnowSQL or snowflake CLI."""
    print(f"\n{'='*60}")
    print(f"Running: {filepath}")
    print(f"{'='*60}")
    # Use snow cli if available, otherwise print instructions
    try:
        result = subprocess.run(
            ["snow", "sql", "-f", filepath, "-c", "default"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print("Success")
        else:
            print(f"Error: {result.stderr}")
            return False
    except FileNotFoundError:
        print(f"[!] 'snow' CLI not found. Run this SQL manually in Snowsight:")
        print(f"    File: {filepath}")
    return True


def run_notebook(filepath):
    """Execute a Jupyter notebook (for local dev)."""
    print(f"\n{'='*60}")
    print(f"Executing notebook: {filepath}")
    print(f"{'='*60}")
    try:
        subprocess.run(
            ["jupyter", "nbconvert", "--to", "notebook", "--execute",
             "--ExecutePreprocessor.timeout=600", filepath],
            check=True
        )
        print(f"Notebook executed successfully: {filepath}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"[!] Could not auto-execute notebook: {e}")
        print(f"    Please run manually in Snowsight or Jupyter.")


def deploy_streamlit():
    """Deploy Streamlit app to Snowflake."""
    print(f"\n{'='*60}")
    print("Deploying Streamlit-in-Snowflake app")
    print(f"{'='*60}")

    deploy_sql = """
CREATE STAGE IF NOT EXISTS PIGEON_CALCUTTA.CHURN_DEMO.STREAMLIT_STAGE;

PUT file://streamlit_app/main.py @PIGEON_CALCUTTA.CHURN_DEMO.STREAMLIT_STAGE/churn_dashboard/ OVERWRITE=TRUE AUTO_COMPRESS=FALSE;
PUT file://streamlit_app/pages/1_Risk_Overview.py @PIGEON_CALCUTTA.CHURN_DEMO.STREAMLIT_STAGE/churn_dashboard/pages/ OVERWRITE=TRUE AUTO_COMPRESS=FALSE;
PUT file://streamlit_app/pages/2_Feature_Explorer.py @PIGEON_CALCUTTA.CHURN_DEMO.STREAMLIT_STAGE/churn_dashboard/pages/ OVERWRITE=TRUE AUTO_COMPRESS=FALSE;
PUT file://streamlit_app/pages/3_Member_Deep_Dive.py @PIGEON_CALCUTTA.CHURN_DEMO.STREAMLIT_STAGE/churn_dashboard/pages/ OVERWRITE=TRUE AUTO_COMPRESS=FALSE;
PUT file://streamlit_app/pages/4_Model_Insights.py @PIGEON_CALCUTTA.CHURN_DEMO.STREAMLIT_STAGE/churn_dashboard/pages/ OVERWRITE=TRUE AUTO_COMPRESS=FALSE;
PUT file://environment.yml @PIGEON_CALCUTTA.CHURN_DEMO.STREAMLIT_STAGE/churn_dashboard/ OVERWRITE=TRUE AUTO_COMPRESS=FALSE;

CREATE OR REPLACE STREAMLIT PIGEON_CALCUTTA.CHURN_DEMO.CHURN_RISK_DASHBOARD
    ROOT_LOCATION = '@PIGEON_CALCUTTA.CHURN_DEMO.STREAMLIT_STAGE/churn_dashboard'
    MAIN_FILE = 'main.py'
    QUERY_WAREHOUSE = 'DEMO_WH'
    COMMENT = 'Credit Union Churn Risk Dashboard - Demo';
"""
    print("To deploy, run the following in Snowsight or via snow CLI:")
    print(deploy_sql)
    print("\nAlternatively, run: snow streamlit deploy --replace")


def main():
    parser = argparse.ArgumentParser(description="Deploy Churn Prediction Demo")
    parser.add_argument("--step", choices=["all", "data", "notebooks", "streamlit"],
                        default="all", help="Which step to run")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  CHURN PREDICTION DEMO - DEPLOYMENT")
    print("  Credit Union | PIGEON_CALCUTTA.CHURN_DEMO")
    print("=" * 60)

    if args.step in ["all", "data"]:
        print("\n[Step 1] Creating schema and generating data...")
        run_sql_file("setup.sql")
        print("\n[Step 1b] Running stored procedures for data generation...")
        print("  Execute in Snowsight:")
        print("    CALL PIGEON_CALCUTTA.CHURN_DEMO.GENERATE_MEMBERS();")
        print("    CALL PIGEON_CALCUTTA.CHURN_DEMO.GENERATE_TRANSACTIONS();")
        print("    CALL PIGEON_CALCUTTA.CHURN_DEMO.GENERATE_DIGITAL_ACTIVITY();")
        print("    CALL PIGEON_CALCUTTA.CHURN_DEMO.GENERATE_PRODUCTS();")
        print("    CALL PIGEON_CALCUTTA.CHURN_DEMO.GENERATE_SERVICE_INTERACTIONS();")

    if args.step in ["all", "notebooks"]:
        print("\n[Step 2] Running feature engineering notebook...")
        run_notebook("notebooks/01_feature_engineering.ipynb")
        print("\n[Step 3] Running model training notebook...")
        run_notebook("notebooks/02_model_training.ipynb")

    if args.step in ["all", "streamlit"]:
        print("\n[Step 4] Deploying Streamlit app...")
        deploy_streamlit()

    print("\n" + "=" * 60)
    print("  DEPLOYMENT COMPLETE")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Open notebooks in Snowsight and run them")
    print("  2. Open the Streamlit app: CHURN_RISK_DASHBOARD")
    print("  3. Review DEMO_SCRIPT.md for presentation flow")


if __name__ == "__main__":
    main()
