import os
import argparse
import torch
import pandas as pd
import numpy as np
import utils
from models.bert_labeler import bert_labeler
from collections import OrderedDict
from datasets.unlabeled_dataset import UnlabeledDataset
from constants import *
from tqdm import tqdm

def collate_fn_no_labels(sample_list):
    """Custom collate function to pad reports in each batch to the max len,
       where the reports have no associated labels
    @param sample_list (List): A list of samples. Each sample is a dictionary with
                               keys 'imp', 'len' as returned by the __getitem__
                               function of ImpressionsDataset

    @returns batch (dictionary): A dictionary with keys 'imp' and 'len' but now
                                 'imp' is a tensor with padding and batch size as the
                                 first dimension. 'len' is a list of the length of 
                                 each sequence in batch
    """
    tensor_list = [s['imp'] for s in sample_list]
    batched_imp = torch.nn.utils.rnn.pad_sequence(tensor_list,
                                                  batch_first=True,
                                                  padding_value=PAD_IDX)
    len_list = [s['len'] for s in sample_list]
    batch = {'imp': batched_imp, 'len': len_list}
    return batch

def load_unlabeled_data(csv_path, batch_size=BATCH_SIZE, num_workers=0,
                        shuffle=False):
    """ Create UnlabeledDataset object for the input reports
    @param csv_path (string): path to csv file containing reports
    @param batch_size (int): the batch size. As per the BERT repository, the max batch size
                             that can fit on a TITAN XP is 6 if the max sequence length
                             is 512, which is our case. We have 3 TITAN XP's
    @param num_workers (int): how many worker processes to use to load data
    @param shuffle (bool): whether to shuffle the data or not  
    
    @returns loader (dataloader): dataloader object for the reports
    """
    collate_fn = collate_fn_no_labels
    dset = UnlabeledDataset(csv_path)
    loader = torch.utils.data.DataLoader(dset, batch_size=batch_size, shuffle=shuffle,
                                         num_workers=num_workers, collate_fn=collate_fn)
    return loader

def _load_checkpoint_state_dict(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint['model_state_dict']
    normalized_state_dict = OrderedDict()
    for key, value in state_dict.items():
        normalized_key = key[7:] if key.startswith('module.') else key
        normalized_state_dict[normalized_key] = value
    return normalized_state_dict


def _build_model(checkpoint_path, device):
    model = bert_labeler()
    model.load_state_dict(_load_checkpoint_state_dict(checkpoint_path, device))
    model = model.to(device)
    model.eval()
    return model


def _is_cuda_execution_error(exc):
    message = str(exc)
    return ('CUDA error' in message or
            'CUBLAS_STATUS_EXECUTION_FAILED' in message or
            'out of memory' in message)


def _run_labeling(checkpoint_path, csv_path, batch_size, device):
    ld = load_unlabeled_data(csv_path, batch_size=batch_size, num_workers=0)
    model = _build_model(checkpoint_path, device)

    y_pred = [[] for _ in range(len(CONDITIONS))]

    print("\nBegin report impression labeling. The progress bar counts the # of batches completed:")
    print("The batch size is %d" % batch_size)
    print("Running on device:", device)

    with torch.no_grad():
        for data in tqdm(ld):
            batch = data['imp'].to(device)
            src_len = data['len']
            attn_mask = utils.generate_attention_masks(batch, src_len, device)
            out = model(batch, attn_mask)

            for j in range(len(out)):
                curr_y_pred = out[j].argmax(dim=1).cpu()
                y_pred[j].append(curr_y_pred)

    for j in range(len(y_pred)):
        y_pred[j] = torch.cat(y_pred[j], dim=0)

    return [t.tolist() for t in y_pred]


def label(checkpoint_path, csv_path, batch_size=BATCH_SIZE, device_preference='auto'):
    """Labels a dataset of reports
    @param checkpoint_path (string): location of saved model checkpoint 
    @param csv_path (string): location of csv with reports

    @returns y_pred (List[List[int]]): Labels for each of the 14 conditions, per report  
    """
    cuda_available = torch.cuda.is_available()
    attempts = []
    if device_preference not in {'auto', 'cpu', 'cuda'}:
        raise ValueError("device_preference must be one of: auto, cpu, cuda")

    if device_preference == 'cpu':
        attempts.append((torch.device("cpu"), 1))
    elif device_preference == 'cuda':
        if not cuda_available:
            raise RuntimeError("CUDA was requested with --device cuda, but no CUDA device is available.")
        attempts.append((torch.device("cuda:0"), batch_size))
        if batch_size > 4:
            attempts.append((torch.device("cuda:0"), 4))
        if batch_size > 1:
            attempts.append((torch.device("cuda:0"), 1))
    else:
        if cuda_available:
            attempts.append((torch.device("cuda:0"), batch_size))
            if batch_size > 4:
                attempts.append((torch.device("cuda:0"), 4))
            if batch_size > 1:
                attempts.append((torch.device("cuda:0"), 1))
        attempts.append((torch.device("cpu"), 1))

    seen = set()
    last_exc = None
    for device, current_batch_size in attempts:
        key = (str(device), current_batch_size)
        if key in seen:
            continue
        seen.add(key)
        try:
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            return _run_labeling(checkpoint_path, csv_path, current_batch_size, device)
        except RuntimeError as exc:
            last_exc = exc
            if device.type == 'cuda' and _is_cuda_execution_error(exc):
                print("CUDA inference failed on %s with batch size %d: %s" %
                      (device, current_batch_size, exc))
                print("Retrying with a safer configuration.")
                continue
            raise

    raise last_exc

def save_preds(y_pred, csv_path, out_path):
    """Save predictions as out_path/labeled_reports.csv 
    @param y_pred (List[List[int]]): list of predictions for each report
    @param csv_path (string): path to csv containing reports
    @param out_path (string): path to output directory
    """
    y_pred = np.array(y_pred)
    y_pred = y_pred.T
    
    df = pd.DataFrame(y_pred, columns=CONDITIONS)
    reports = pd.read_csv(csv_path)['Report Impression']

    df['Report Impression'] = reports.tolist()
    new_cols = ['Report Impression'] + CONDITIONS
    df = df[new_cols]

    df.replace(0, np.nan, inplace=True) #blank class is NaN
    df.replace(3, -1, inplace=True)     #uncertain class is -1
    df.replace(2, 0, inplace=True)      #negative class is 0 
    
    df.to_csv(os.path.join(out_path, 'labeled_reports.csv'), index=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Label a csv file containing radiology reports')
    parser.add_argument('-d', '--data', type=str, nargs='?', required=True,
                        help='path to csv containing reports. The reports should be \
                              under the \"Report Impression\" column')
    parser.add_argument('-o', '--output_dir', type=str, nargs='?', required=True,
                        help='path to intended output folder')
    parser.add_argument('-c', '--checkpoint', type=str, nargs='?', required=True,
                        help='path to the pytorch checkpoint')
    parser.add_argument('-b', '--batch_size', type=int, default=BATCH_SIZE,
                        help='batch size for inference; lower this if GPU memory is limited')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto',
                        help='device for inference: auto tries CUDA first then falls back to CPU')
    args = parser.parse_args()
    csv_path = args.data
    out_path = args.output_dir
    checkpoint_path = args.checkpoint
    batch_size = args.batch_size
    device_preference = args.device

    os.makedirs(out_path, exist_ok=True)
    y_pred = label(checkpoint_path, csv_path, batch_size=batch_size,
                   device_preference=device_preference)
    save_preds(y_pred, csv_path, out_path)
