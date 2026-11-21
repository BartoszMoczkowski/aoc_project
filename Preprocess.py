import numpy as np
import os
import cv2
import matplotlib.pyplot as plt




class Process:
    def __init__(self,sciezka:str) -> None:
        '''
        Konstruktor zawierajacy listy ścieżek w którym będą przechowywanie obrazy , lista różnic pomiędzy klatkami, 
        
        '''
        self.sciezka=sciezka
        self.sciezki:list[str]=[]
        self.klatka_ostatnia:np.ndarray | None=None
        self.roznice:list[float]=[]


    def wycztywanie(self)-> list[str]:
        '''
        Funkcja wyczytywania obrazów

        1. Do tej listy scieżek będa pobieranie obrazy(jako połączenie sciezki i nazwy obrazu) z katalogów scieżek 
        2. Posortowanie tej listy wzgledem numerów klatek,które są nazwane w pojedyczym pilku.

        Zwracamy 
        Posortowanie obrazy reprezentujące klatki wideo,czyli images.

        '''
        self.sciezki=[os.path.join(self.sciezka,pilk) for pilk in os.listdir(self.sciezka) if pilk.lower().endswith(".jpg")]
        images=sorted(self.sciezki,key=lambda x:os.path.basename(x).split(".")[0])
        return images

    def preprocesing(self)->np.ndarray :
        '''
        Funkcja przeksztąłcająca te obrazy na NumPY'a uzywając biblioteki Open-CV 
        Zwraca przekształcone obrazy  jako images_numpy
        '''
        images=self.wycztywanie()
        images_numpy=[cv2.imdecode(np.fromfile(s,dtype=np.uint8),cv2.IMREAD_COLOR) for s in images if s is not None]
        if any(image is None for image in images_numpy):
            raise ValueError("Nie udało się wczytać obrazu")
        else:
            images_cvt=[cv2.cvtColor(i,cv2.COLOR_BGR2RGB).astype(np.float32) for i in images_numpy if i is not None]
        images_numpy=np.stack(images_cvt)/255.0
        self.roznice=[np.mean(np.abs(images_numpy[i]-images_numpy[i-1])) for i in range(1,len(images_numpy))]
        return images_numpy