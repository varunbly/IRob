ROBOTICS (ECE670/CSE633), IIIT-DELHI - FINAL PROJECT SUBMISSION - GROUP 9
Deep Lagrangian Networks for Computed-Torque Control of the OpenMANIPULATOR-X

Group members
  Divanshu Jain    2024198
  Parth Choyal     2024403
  Keshav Singh     2024300
  Varun Agarwal    2024605
Instructor: Dr. Sayan Basu Roy

Contents
  01_Presentation/
    Group9_DeLaN_Final_Presentation.pptx   final slides (videos embedded)
    Group9_DeLaN_Final_Presentation.pdf    same slides as PDF (backup slides included)
  02_Report/
    Group9_DeLaN_Report.pdf                project report
  03_Demo_Video/
    Group9_DeLaN_Demo.mp4                  demonstration video, 2 min 16 s, with captions:
                                           how the controller works, DeLaN on four paths,
                                           the black-box MLP on the same paths, the fast
                                           figure-8, and a results summary
    clips/01-04_DeLaN_*.mp4                DeLaN computed-torque control on each path
    clips/05-09_MLP_*.mp4                  same-size MLP controller on each path, with
                                           DeLaN overlaid on the plot for comparison
  04_Code/omx_delan/
    full source code, datasets, trained weights, results tables (results/*.md)
    and figures. README.md there lists every script and what it produces.

Quick start (Python 3.10-3.12)
  cd 04_Code/omx_delan
  python -m venv .venv
  source .venv/bin/activate          (Windows: .venv\Scripts\activate)
  pip install -r requirements.txt
  python scripts/demo.py --shape square     live demo with the trained weights (< 1 min)
  ./run_all.sh                              all experiments (about 40 min on 2 CPU cores)
