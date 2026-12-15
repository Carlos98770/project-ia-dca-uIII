import torch,numpy as np
from torchvision import datasets,transforms
from torch.utils.data import DataLoader,Subset,TensorDataset
from sklearn.model_selection import train_test_split
CLASSES=['avião','automóvel','pássaro','gato','cervo','cachorro','sapo','cavalo','navio','caminhão']
def loaders(a):
    g=torch.Generator().manual_seed(a.seed)
    def dl(ds,shuffle=False):return DataLoader(ds,batch_size=a.batch,shuffle=shuffle,num_workers=a.workers,generator=g if shuffle else None,pin_memory=torch.cuda.is_available() and not a.smoke)
    if a.smoke:
        x=torch.rand(320,3,32,32,generator=g);y=torch.arange(320)%10
        return tuple(dl(TensorDataset(x[l:r],y[l:r]),i==0) for i,(l,r) in enumerate([(0,160),(160,240),(240,320),(0,160)]))
    norm=transforms.Normalize((.4914,.4822,.4465),(.2470,.2435,.2616))
    aug=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),norm]);ev=transforms.Compose([transforms.ToTensor(),norm])
    tr=datasets.CIFAR10(a.data,train=True,download=True,transform=aug); clean=datasets.CIFAR10(a.data,train=True,download=False,transform=ev);te=datasets.CIFAR10(a.data,train=False,download=True,transform=ev)
    i,j=train_test_split(np.arange(len(tr)),test_size=5000,stratify=tr.targets,random_state=a.seed)
    return dl(Subset(tr,i),True),dl(Subset(clean,j)),dl(te),dl(Subset(clean,i[:2560]))
