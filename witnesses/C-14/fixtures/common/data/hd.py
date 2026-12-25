import os
import numpy as np
import torch
import librosa
import torchaudio
import soundfile
import urllib.request
import tarfile

from torch.utils.data import Dataset, DataLoader




def amplitude_to_decibel(x, amin=1e-10, dynamic_range=80.0):
    """[K] Convert (linear) amplitude to decibel (log10(x)).

    x: Keras *batch* tensor or variable. It has to be batch because of sample-wise `K.max()`.

    amin: minimum amplitude. amplitude smaller than `amin` is set to this.

    dynamic_range: dynamic_range in decibel

    """
    log_spec = 10 * torch.log(torch.maximum(x, torch.ones_like(x)*amin)) / torch.log(torch.tensor([10]))
    log_spec = log_spec - torch.max(log_spec)  # [-?, 0]
    log_spec = torch.maximum(log_spec, torch.ones_like(log_spec)-1 * dynamic_range)  # [-80, 0]
    return log_spec



class SHD_MelDataset(Dataset):
    # Code from: https://github.com/gauthierboeshertz/lpRNN_loihi/blob/main/shd/shdANN/shd_dataset.py
    def __init__(
        self,
        path_to_dataset,
        is_train=True,
        hop_length=128,
        n_fft=1024,
        n_mels=80,
        augment=False,
        min_max_norm=False,
        max_files=None,
    ):
        super().__init__()
        self.min_max_norm = min_max_norm
        self.is_train = is_train
        self.path_to_dataset = path_to_dataset
        self.max_files = max_files
        
        # Download and prepare data if needed
        self._download_and_prepare_data()
        
        self.partition_txt = os.path.join(path_to_dataset,f"{'train' if is_train else 'test'}_filenames.txt")
        self.data = []
        self.labels = []
        self.tasks = []
        self.audios,self.labels = self.load_data()
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.f_min = 40
        self.f_max = self.dim/2
        self.augment = augment
        self.mel_basis = torch.from_numpy(librosa.filters.mel(sr=48000,
                                                              n_fft=self.n_fft,
                                                              n_mels=self.n_mels,
                                                              htk=False,
                                                              norm=1))
        self.spec = torchaudio.transforms.Spectrogram(n_fft=self.n_fft,hop_length=(hop_length),win_length=self.n_fft,power=2,center=True)
        self.create_mels()

    def _download_and_prepare_data(self):
        """Download Heidelberg Digits audio dataset if not already present."""
        
        # Create dataset directory if it doesn't exist
        os.makedirs(self.path_to_dataset, exist_ok=True)
        
        # Check if files already exist
        train_txt = os.path.join(self.path_to_dataset, "train_filenames.txt")
        test_txt = os.path.join(self.path_to_dataset, "test_filenames.txt")
        audio_dir = os.path.join(self.path_to_dataset, "audio")
        
        if os.path.exists(train_txt) and os.path.exists(test_txt) and os.path.exists(audio_dir):
            print("Heidelberg Digits dataset already exists, skipping download.")
            return
        
        print("Downloading Heidelberg Digits audio dataset...")

        # Download URL from README
        audio_url = "https://zenkelab.org/datasets/hd_audio.tar.gz"
        audio_tar_path = os.path.join(self.path_to_dataset, "hd_audio.tar.gz")
        
        # Download the audio files
        urllib.request.urlretrieve(audio_url, audio_tar_path)
        
        # Extract the tar.gz file
        with tarfile.open(audio_tar_path, 'r:gz') as tar:
            tar.extractall(self.path_to_dataset)
        
        # Remove the tar file
        os.remove(audio_tar_path)
        print("Heidelberg Digits dataset downloaded and prepared successfully.")

    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        return self.all_mels[idx], self.labels[idx]
    
    def load_data(self):
        with open(self.partition_txt, 'r') as file:
            file_paths = file.readlines()
        directory = os.path.join(os.path.dirname(self.partition_txt),"audio")
        file_paths = [os.path.join(directory, f.strip()) for f in file_paths]
        if self.max_files is not None:
            file_paths = file_paths[: self.max_files]
        audios = []
        print("Length of the dataset: ", len(file_paths))
        audios_length = []
        labels = []
        i = 0
        for f in file_paths:
            audios.append(soundfile.read(f)[0])
            audios_length.append(audios[-1].shape[0])
            filename = os.path.basename(f)
            is_english = "english" in filename 
            digit = int(filename.split("digit-")[1].split(".")[0])
            labels.append(digit + (10 if is_english else 0))
            #if i > 0 and i % 100 == 0:
            #    break
            i += 1
        self.dim = int(np.percentile(audios_length, 90))
        self.length = len(audios)
        return audios,labels
    
    def create_mels(self):
        first_input = self.get_mel([0])[0]
        self.all_mels = torch.zeros((self.__len__(),*first_input.shape))
        self.all_mels[0] = self.normalize(first_input.unsqueeze(0))
        for idx in range(1,self.__len__(),64):
            pl = 64 if self.__len__() - idx >= 64 else self.__len__() - idx
            inputs_idx = list(range(idx,idx+pl))
            self.all_mels[idx:idx+pl] = self.get_mel(inputs_idx)
        self.all_mels= self.normalize(self.all_mels)
        self.all_mels = self.all_mels.permute(0,2,1)

    def normalize(self,x):
        if self.min_max_norm:
            x = (x - torch.min(x,1,keepdim=True).values)/(torch.max(x,1,keepdim=True).values - torch.min(x,1,keepdim=True).values + 1e-10)
        else:
            x = (x - torch.mean(x,[1,2],True))/(torch.std(x,[1,2],True,True) + 1e-10)
        return x
    
    def melspec(self,x):
        new_spec = self.spec(x)
        new_mel = torch.matmul(self.mel_basis,new_spec)
        new_mel = torch.sqrt(new_mel)
        new_mel = amplitude_to_decibel(new_mel)
        #pads 0
        new_mel = new_mel[...,1:]
        return new_mel
    
    def cut_audio(self,curX):
        X = torch.zeros((self.dim)).float()
            #curX could be bigger or smaller than self.dim
        if curX.shape[0] == self.dim:
            X = curX
            #print('Same dim')
        elif curX.shape[0] > self.dim: #bigger
            #we can choose any position in curX-self.dim
            X = curX[-self.dim:]
            #print('File dim bigger')
        else: #smaller
            X[-curX.shape[0]:] = curX
            #print('File dim smaller')
        return X
    
    def get_mel(self,input_indices):
        torch_inputs = torch.empty(len(input_indices),self.dim)
        for i,input_idx in enumerate(input_indices):
            curX = torch.from_numpy(self.audios[input_idx]).float()
            torch_inputs[i] = self.cut_audio(curX)
            
        torch_inputs = self.melspec(torch_inputs)
        return torch_inputs
    

def get_hd_mel_loaders(
    data_cfg,
    seed: int = 5544,
    train_max_files: int | None = None,
    skip_test_loader: bool = False,
):
    """Build HD-Mel PyTorch loaders.

    train_max_files: if set, only the first N train files are loaded and
        preprocessed (faster for diagnostics).
    skip_test_loader: if True, val/test loaders reuse the train dataset
        (no test split build). Training scripts should leave this False.
    """

    g = torch.Generator()
    g.manual_seed(seed)

    train_ds = SHD_MelDataset(
        data_cfg.root,
        is_train=True,
        hop_length=data_cfg.hop_length,
        min_max_norm=data_cfg.min_max_norm,
        n_mels=data_cfg.n_mels,
        max_files=train_max_files,
    )
    # num_workers=0 for jax compatibility
    train_dl = DataLoader(
        train_ds,
        batch_size=data_cfg.batch_size,
        num_workers=0,
        drop_last=False,
        shuffle=True,
        generator=g,
    )
    if skip_test_loader:
        val_dl = DataLoader(
            train_ds,
            batch_size=data_cfg.batch_size,
            shuffle=False,
            num_workers=0,
        )
        test_dl = DataLoader(
            train_ds,
            batch_size=data_cfg.batch_size,
            shuffle=False,
            num_workers=0,
        )
        return train_dl, val_dl, test_dl

    test_ds = SHD_MelDataset(
        data_cfg.root,
        is_train=False,
        hop_length=data_cfg.hop_length,
        min_max_norm=data_cfg.min_max_norm,
        n_mels=data_cfg.n_mels,
    )
    val_dl = DataLoader(
        test_ds, batch_size=data_cfg.batch_size, shuffle=False, num_workers=0
    )
    test_dl = DataLoader(
        test_ds, batch_size=data_cfg.batch_size, shuffle=False, num_workers=0
    )

    return train_dl, val_dl, test_dl