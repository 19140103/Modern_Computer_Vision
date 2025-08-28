# 裁剪缩放为灰度图并展示像素值矩阵 ##
# import cv2, matplotlib.pyplot as plt
# img = cv2.imread('MyImage.jpg')#读取图片到img变量中
# img = img[50:250,40:240]#裁剪图片，原点 (0,0)：位于图片的「左上角」，第一个参数为高度，第二个参数为宽度，图片大小调整为200x200，并将BGR格式转换为灰度图
# ##1.将图片转换为灰度图数组
# img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)#OpenCV 读取 JPG 等彩色图像时，默认会将其解析为BGR模式的彩色图，转为灰度图数组，BGR TO GRAY
# ##显示图片
# plt.imshow(img_gray, cmap='gray')#加载灰度图,默认映射非灰度图，需要指定cmap='gray'
# plt.show()
# ##2.下采样，将图片转换为25*25的数组，并展示
# img_gray_small = cv2.resize(img_gray,(25,25))
# plt.imshow(img_gray_small, cmap='gray')
# plt.show()
# ##3.输出图片像素值矩阵
# print(img_gray_small)#25x25的数组
# 裁剪缩放彩色图并展示像素值矩阵 ##
import cv2, matplotlib.pyplot as plt
img = cv2.imread('MyImage.jpg')#读取图片到img变量中
img = img[50:250,40:240]#裁剪图片，只保留中间部分，图片大小调整为200x200
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)#将BGR格式转换为RGB格式，OpenCV 读取 JPG 等彩色图像时，默认会将其解析为BGR模式的彩色图
plt.imshow(img)#加载彩色图
print(img.shape)#输出图片大小
plt.show()