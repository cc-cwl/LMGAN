import os
import shutil


def copy_and_rename_images(src_folder, dst_folder):
    # 确保目标文件夹存在
    if not os.path.exists(dst_folder):
        os.makedirs(dst_folder)

    # 遍历源文件夹中的所有文件
    for filename in os.listdir(src_folder):
        if '_fake_B' in filename:
            # 构建完整的文件路径
            src_path = os.path.join(src_folder, filename)

            # 确保是文件而不是文件夹
            if os.path.isfile(src_path):
                # 修改文件名，去掉_fake_A
                new_filename = filename.replace('_fake_B', '')
                dst_path = os.path.join(dst_folder, new_filename)

                # 复制文件到目标文件夹
                shutil.copy(src_path, dst_path)
                print(f"Copied and renamed: {src_path} to {dst_path}")


# 示例用法
src_folder = './results/selfie2anime_attentiongan/test_200/images'  # 替换为源文件夹路径
dst_folder = './results/selfie2anime_attentiongan/test_200/images_fake_B'  # 替换为目标文件夹路径

copy_and_rename_images(src_folder, dst_folder)
