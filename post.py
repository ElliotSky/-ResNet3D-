import requests

def send_data(gif_path, string_param, url):
    # 准备文件和数据
    files = {'file': open(gif_path, 'rb')}
    data = {'param': string_param}

    # 发送 POST 请求
    response = requests.post(url, files=files, data=data)

    # 输出响应
    print(response.text)
    
def read_string_from_file(file_path):
    try:
        with open(file_path, 'r') as file:
            # 读取文件内容
            data = file.read()
            return data
    except FileNotFoundError:
        print(f"文件未找到: {file_path}")
        return None
    except Exception as e:
        print(f"读取文件时发生错误: {e}")
        return None
    
# 使用示例（与 predict.py 中保持一致的目录结构）
gif_path = 'data/predict/test.webm'
file_path = 'data/predict/predtxt.txt'
string_param = read_string_from_file(file_path)
url = 'http://182.92.200.95:8000/app01/getpram/'
send_data(gif_path, string_param, url)