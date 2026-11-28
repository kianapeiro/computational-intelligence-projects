import os
import numpy as np
from PIL import Image
from mytorch.tensor import Tensor
import threading
from queue import Queue

class DataLoader:
       def __init__(self, train_addr, test_addr):
           self.train_addr = train_addr
           self.test_addr = test_addr
           self.train_data = []
           self.test_data = []
           self.train_batch_size = None
           self.test_batch_size = None

       def load(self, train_batch_size, test_batch_size):
           self.train_batch_size = train_batch_size
           self.test_batch_size = test_batch_size
           # Preload images in parallel
           self.train_data = self._load_dataset(self.train_addr, train_batch_size)
           self.test_data = self._load_dataset(self.test_addr, test_batch_size)

       def _load_dataset(self, addr, batch_size):
           data = []
           classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
           image_queue = Queue()
           threads = []

           def load_images(cls, cls_idx):
               cls_dir = os.path.join(addr, cls)
               for img_name in os.listdir(cls_dir):
                   img_path = os.path.join(cls_dir, img_name)
                   img = np.array(Image.open(img_path).convert('L'))  # Grayscale
                   image_queue.put((img, cls_idx))

           # Start threads
           for cls_idx, cls in enumerate(classes):
               t = threading.Thread(target=load_images, args=(cls, cls_idx))
               t.start()
               threads.append(t)

           # Collect images
           images, labels = [], []
           while any(t.is_alive() for t in threads) or not image_queue.empty():
               try:
                   img, label = image_queue.get(timeout=1)
                   images.append(img)
                   labels.append(label)
               except:
                   continue
           for t in threads:
               t.join()

           # Convert to batches
           images = np.array(images, dtype=np.float64)
           labels = np.array(labels, dtype=np.int64)
           num_samples = len(images)
           batches = []
           for i in range(0, num_samples, batch_size):
               batch_images = images[i:i+batch_size]
               batch_labels = labels[i:i+batch_size]
               if len(batch_images) == batch_size:  # Only full batches
                   batches.append((Tensor(batch_images, requires_grad=True), Tensor(batch_labels, requires_grad=False)))
           return batches

       def getTrain(self):
           return self.train_data

       def getTest(self):
           return self.test_data