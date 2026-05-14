python label.py -d=sample_reports.csv -o=/media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/result -c=/media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/checkpoints/chexbert.pth
python label.py --device cpu -d /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/data/ground_truth_report.csv -o /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/result/idu_true -c /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/checkpoints/chexbert.pth
python label.py --device cpu -d /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/data/generated_report.csv -o /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/result/idu_predict -c /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/checkpoints/chexbert.pth


python label.py --device cpu -d /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/data/iu_generated_report.csv -o /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/result/idu_predict -c /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/checkpoints/chexbert.pth

python label.py --device cpu -d /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/data/iu_ground_truth_report.csv -o /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/result/idu_true -c /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/checkpoints/chexbert.pth


python label.py --device cpu -d /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/data/mimic_generated_report.csv -o /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/result/mimic_predict -c /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/checkpoints/chexbert.pth

python label.py --device cpu -d /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/data/mimic_ground_truth_report.csv -o /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/result/mimic_true -c /media/desk16/zhiwei/paper_code/ahgnn_project/mcxrAgent/CheXbert/checkpoints/chexbert.pth

