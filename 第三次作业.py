import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def load_image_gray(filepath):
    """
    读取图像并转换为灰度图的辅助函数
    """
    img = cv2.imdecode(np.fromfile(filepath, dtype=np.uint8), cv2.IMREAD_COLOR)

def show_images(images, titles, figsize=(15, 5)):

    plt.figure(figsize=figsize)
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    for i, (img, title) in enumerate(zip(images, titles)):
        plt.subplot(1, len(images), i + 1)
        plt.imshow(img, cmap='gray')
        plt.title(title)
        plt.axis('off')
    plt.show()

# 任务 1: 梯度算子 (Sobel 实现)
def task1_sobel_gradient(img):
    
    # 1. 手动定义 Sobel 卷积核
    Kx = np.array([[-1, 0, 1], 
                   [-2, 0, 2], 
                   [-1, 0, 1]], dtype=np.float32)
    
    Ky = np.array([[-1, -2, -1], 
                   [0, 0, 0], 
                   [1, 2, 1]], dtype=np.float32)
    
    # 2. 进行卷积操作 (作业允许调用 filter2D 进行基础卷积)
    Ix = cv2.filter2D(img, cv2.CV_64F, Kx)
    Iy = cv2.filter2D(img, cv2.CV_64F, Ky)
    
    # 3. 计算梯度幅值
    magnitude = cv2.magnitude(Ix, Iy)
    
    # 4. 可视化结果
    show_images([img, np.abs(Ix), np.abs(Iy), magnitude], 
                ['原图', 'X方向梯度', 'Y方向梯度', '梯度幅值'])

# 任务 2: 手动实现 Canny 边缘检测
def task2_manual_canny(img, low_thresh=50, high_thresh=150):
    print("--- 正在执行任务 2: 手动 Canny 边缘检测 ---")
    
    # 1. 高斯模糊 (降噪)
    blurred = cv2.GaussianBlur(img, (5, 5), 1.4)
    
    # 2. 计算梯度幅值和方向 (使用 Sobel)
    gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    
    magnitude = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True) # 获取角度 (0-360)
    
    # 3. 非极大值抑制 (NMS)
    h, w = img.shape
    nms_img = np.zeros((h, w), dtype=np.float32)
    
    for i in range(1, h-1):
        for j in range(1, w-1):
            q = 255
            r = 255
            
            # 角度 0度 (左右)
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q = magnitude[i, j+1]
                r = magnitude[i, j-1]
            # 角度 45度 (右上左下)
            elif (22.5 <= angle[i,j] < 67.5):
                q = magnitude[i+1, j-1]
                r = magnitude[i-1, j+1]
            # 角度 90度 (上下)
            elif (67.5 <= angle[i,j] < 112.5):
                q = magnitude[i+1, j]
                r = magnitude[i-1, j]
            # 角度 135度 (左上右下)
            elif (112.5 <= angle[i,j] < 157.5):
                q = magnitude[i-1, j-1]
                r = magnitude[i+1, j+1]

            if (magnitude[i,j] >= q) and (magnitude[i,j] >= r):
                nms_img[i,j] = magnitude[i,j]
            else:
                nms_img[i,j] = 0

    # 4 & 5. 双阈值检测与边缘连接 (迟滞现象)
    res = np.zeros((h,w), dtype=np.uint8)
    
    weak = 50       # 弱边缘
    strong = 255    # 强边缘
    
    strong_i, strong_j = np.where(nms_img >= high_thresh)
    weak_i, weak_j = np.where((nms_img <= high_thresh) & (nms_img >= low_thresh))
    
    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak
    
    # 边缘连接
    for i in range(1, h-1):
        for j in range(1, w-1):
            if res[i,j] == weak:
                try:
                    # 检查8邻域是否有强边缘
                    if ((res[i+1, j-1] == strong) or (res[i+1, j] == strong) or (res[i+1, j+1] == strong)
                        or (res[i, j-1] == strong) or (res[i, j+1] == strong)
                        or (res[i-1, j-1] == strong) or (res[i-1, j] == strong) or (res[i-1, j+1] == strong)):
                        res[i, j] = strong
                    else:
                        res[i, j] = 0
                except IndexError:
                    pass
    
    show_images([img, magnitude, nms_img, res], 
                ['原图', '梯度幅值', 'NMS结果', '最终 Canny 边缘'])

# 任务 3: 手动实现 Harris 角点检测
def task3_manual_harris(img, block_size=2, k=0.04, threshold_ratio=0.01):
    print(f"--- 正在执行任务 3: Harris 角点检测 (窗口大小: {block_size}) ---")
    
    # 1. 计算图像梯度
    dx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    dy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    
    # 2. 计算导数乘积
    Ixx = dx**2
    Ixy = dx*dy
    Iyy = dy**2
    
    # 3. 高斯加权 (模拟窗口求和)
    Sxx = cv2.GaussianBlur(Ixx, (5, 5), 0)
    Sxy = cv2.GaussianBlur(Ixy, (5, 5), 0)
    Syy = cv2.GaussianBlur(Iyy, (5, 5), 0)
    
    # 4. 计算响应 R
    detM = (Sxx * Syy) - (Sxy**2)
    traceM = Sxx + Syy
    R = detM - k * (traceM**2)
    
    # 5. 阈值与可视化
    R_norm = cv2.normalize(R, None, 0, 255, cv2.NORM_MINMAX)
    dst = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    threshold = threshold_ratio * R.max()
    
    offset = block_size // 2
    height, width = img.shape
    
    # 检测局部最大值
    for y in range(offset, height - offset):
        for x in range(offset, width - offset):
            value = R[y, x]
            if value > threshold:
                local_patch = R[y-1:y+2, x-1:x+2]
                if value == np.max(local_patch):
                    cv2.circle(dst, (x, y), 3, (0, 0, 255), -1)

    show_images([img, R_norm, dst], 
                ['原图', '响应函数 R', f'Harris 角点 (k={k})'])

# 任务 4: 直方图均衡化
def task4_hist_equalization(img):
    print("--- 正在执行任务 4: 直方图均衡化 ---")
    
    # 1. 计算直方图
    hist, bins = np.histogram(img.flatten(), 256, [0,256])
    
    # 2. 计算累积分布 (CDF)
    cdf = hist.cumsum()
    
    # 3. 归一化 CDF
    cdf_m = np.ma.masked_equal(cdf, 0)
    cdf_m = (cdf_m - cdf_m.min()) * 255 / (cdf_m.max() - cdf_m.min())
    cdf = np.ma.filled(cdf_m, 0).astype('uint8')
    
    # 4. 映射像素
    img_equalized = cdf[img]
    
    # 可视化
    plt.figure(figsize=(12, 6))
    
    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('原图')
    
    plt.subplot(2, 2, 2)
    plt.hist(img.flatten(), 256, [0,256], color = 'r')
    plt.title('原图直方图')
    
    plt.subplot(2, 2, 3)
    plt.imshow(img_equalized, cmap='gray')
    plt.title('均衡化后图像')
    
    plt.subplot(2, 2, 4)
    plt.hist(img_equalized.flatten(), 256, [0,256], color = 'r')
    plt.title('均衡化后直方图')
    
    plt.tight_layout()
    plt.show()

# 主程序入口
if __name__ == "__main__":
    image_path = '/home/xcg/桌面/xcg.jpg'
    
    try:
        # 加载图像
        original_img = load_image_gray(image_path)
        
        # 1. 梯度算子
        task1_sobel_gradient(original_img)
        
        # 2. Canny 边缘检测
        task2_manual_canny(original_img, low_thresh=30, high_thresh=100)
        
        # 3. Harris 角点检测 (运行两次以分析窗口大小影响)
        task3_manual_harris(original_img, block_size=2)
        task3_manual_harris(original_img, block_size=5)
        
        # 4. 直方图均衡化
        task4_hist_equalization(original_img)
        
    except Exception as e:
        print(f"程序运行出错: {e}")