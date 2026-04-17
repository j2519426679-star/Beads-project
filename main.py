from flask import Flask, render_template, request, jsonify, send_from_directory
from PIL import Image, ImageEnhance
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# --- 核心初始化 ---
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 确保兼容性
try:
    LANCZOS = Image.Resampling.LANCZOS
    NEAREST = Image.Resampling.NEAREST
except AttributeError:
    LANCZOS = Image.LANCZOS
    NEAREST = Image.NEAREST
# ==============================================
# 1. 基础准备：导入工具库 + 兼容旧版本
# ==============================================
from PIL import Image, ImageEnhance
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

# 兼容不同版本的Pillow库，避免图片处理报错
try:
    LANCZOS = Image.Resampling.LANCZOS
    NEAREST = Image.Resampling.NEAREST
except AttributeError:
    LANCZOS = Image.LANCZOS
    NEAREST = Image.NEAREST


# ==============================================
# 2. 工具1：色板管理器（BeadPalette）
# ==============================================
class BeadPalette:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.colors = {}
        self._load_palette()

    def _load_palette(self):
        try:
            # 1. 读取 CSV，确保识别表头
            df = pd.read_csv(self.csv_path, encoding="utf-8")

            # 2. 自动清理列名中可能存在的空格（防止因空格导致找不到列）
            df.columns = df.columns.str.strip()

            # 3. 打印当前识别到的列名，方便你在控制台核对
            print(f"📊 CSV Columns identified: {df.columns.tolist()}")

            for _, row in df.iterrows():
                # 直接使用截屏中的列名进行匹配
                code = str(row["code"])
                # 强制转换为整数，确保颜色计算准确
                r = int(row["rgb_r"])
                g = int(row["rgb_g"])
                b = int(row["rgb_b"])

                self.colors[code] = (r, g, b)

            print(f"✅ Successfully matched {len(self.colors)} Artkal colors!")

        except Exception as e:
            print(f"❌ Error: Could not process CSV data. Details: {e}")

    def get_rgb_by_code(self, code):
        return self.colors.get(code, (255, 255, 255))


# ==============================================
# 3. 工具2：图片处理器（ImageProcessor）
# ✅ 核心保留：强制纯白匹配A01 + 自动识别主体最多颜色
# ==============================================
class ImageProcessor:
    def __init__(self, palette):
        self.palette = palette
        self.bg_threshold = 253  # 外部背景判定阈值（仅边缘生效）

    def load_and_preprocess(self, img_path):
        img = Image.open(img_path).convert("RGBA")
        arr = np.array(img)
        rgb = arr[:, :, :3]
        # 外部背景 = RGB全>253 → 标记为背景掩码(True=无A01、纯空白)
        bg_mask = (rgb > self.bg_threshold).all(axis=2)
        arr[bg_mask] = [255, 255, 255, 255]
        img = Image.fromarray(arr)
        img = self._enhance_img(img)
        return img, bg_mask

    def _enhance_img(self, img):
        return ImageEnhance.Contrast(ImageEnhance.Brightness(img).enhance(1.05)).enhance(1.05)

    def resize_to_template(self, img, bg_mask, target_w, target_h):
        ratio = max(target_w / img.size[0], target_h / img.size[1])
        new_w, new_h = int(img.size[0] * ratio), int(img.size[1] * ratio)
        img = img.resize((new_w, new_h), LANCZOS)
        bg_mask = Image.fromarray(bg_mask).resize((new_w, new_h), NEAREST)
        bg_mask = np.array(bg_mask)
        crop_x = (new_w - target_w) // 2
        crop_y = (new_h - target_h) // 2
        img = img.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))
        bg_mask = bg_mask[crop_y:crop_y + target_h, crop_x:crop_x + target_w]
        return img, bg_mask

    def pixelize(self, img, bg_mask, w, h):
        pixel_img = img.resize((w, h), NEAREST).convert("RGB")
        pixel_mat = np.array(pixel_img)
        pixel_mask = Image.fromarray(bg_mask).resize((w, h), NEAREST)
        pixel_mask = np.array(pixel_mask)
        return pixel_mat, pixel_mask

    def match_color(self, pixel_rgb):
        if not isinstance(pixel_rgb, (tuple, list)) or len(pixel_rgb) != 3:
            return None

        # ✅ 核心保留：强制纯白（255,255,255）直接返回A01
        if pixel_rgb == (255, 255, 255):
            return "A01"

        # 其他颜色正常匹配
        best_code = None
        min_dist = float("inf")
        for code, bead_rgb in self.palette.colors.items():
            dr = int(pixel_rgb[0]) - int(bead_rgb[0])
            dg = int(pixel_rgb[1]) - int(bead_rgb[1])
            db = int(pixel_rgb[2]) - int(bead_rgb[2])
            dist = dr * dr + dg * dg + db * db
            if dist < min_dist:
                min_dist = dist
                best_code = code
        return best_code

    # ✅ 自动识别主体区域像素最多的颜色代码
    def get_main_color(self, pixel_mat, bg_mask):
        color_counter = Counter()
        h, w = pixel_mat.shape[:2]

        # 遍历所有像素，仅统计主体区域（bg_mask=False）的颜色
        for y in range(h):
            for x in range(w):
                if bg_mask[y, x]:  # 跳过背景区域
                    continue
                rgb = tuple(pixel_mat[y, x])
                color_code = self.match_color(rgb)
                if color_code and color_code != "A01":  # 排除A01（白色）
                    color_counter[color_code] += 1

        # 返回出现次数最多的颜色代码（默认A02兜底）
        if color_counter:
            main_color = color_counter.most_common(1)[0][0]
            print(f"✅ Auto identified main color: {main_color}")
            return main_color
        return "A02"


# ==============================================
# 4. 工具3：图纸生成器（TemplateGenerator）
# ✅ 核心保留：系带/两臂使用自动识别的主题色
# ==============================================
class TemplateGenerator:
    @staticmethod
    def luggage_tag(pattern, bg_mask, palette, main_color_code):
        h, w, _ = pattern.shape
        cx, cy = w // 2, int(h * 0.12)
        # 扩展图案（添加系带区域）
        if cy < 4:
            pattern = np.vstack([np.full((4 - cy, w, 3), 255, np.uint8), pattern])
            # 新增区域默认设为背景（True=无A01）
            bg_mask = np.vstack([np.full((4 - cy, w), True), bg_mask])
            cy = 4
        # 打孔区域设为背景（True=无A01、纯空白）
        pattern[cy:cy + 2, cx - 1:cx + 2] = 255
        bg_mask[cy:cy + 2, cx - 1:cx + 2] = True

        # 使用自动识别的主题色
        theme_rgb = palette.get_rgb_by_code(main_color_code)
        strap_len = 28
        strap = np.full((strap_len, w, 3), 255, np.uint8)
        # 1. 先把整个系带区域设为背景（True=无A01、纯空白）
        strap_mask = np.full((strap_len, w), True)
        mid = w // 2
        # 2. 仅把系带线条部分设为主体（False=填充主题色）
        strap_mask[:, mid - 1:mid + 1] = False  # 系带竖线
        strap_mask[0:4, mid - 2:mid + 2] = False  # 上系带头
        strap_mask[-4:, mid - 2:mid + 2] = False  # 下系带头
        # 3. 给系带线条上主题色
        strap[:, mid - 1:mid + 1] = theme_rgb
        strap[0:4, mid - 2:mid + 2] = theme_rgb
        strap[-4:, mid - 2:mid + 2] = theme_rgb
        # 4. 系带缺口设为背景（True=无A01）
        strap_mask[-3:-1, mid - 1:mid + 1] = True
        strap[-3:-1, mid - 1:mid + 1] = 255

        # 合并图案和掩码（主体+系带）
        final_pattern = np.vstack([pattern, strap])
        final_mask = np.vstack([bg_mask, strap_mask])
        return final_pattern, final_mask

    @staticmethod
    def cable_organizer(pattern, bg_mask, palette, main_color_code):
        h, w_main, _ = pattern.shape
        arm_height = max(2, min(4, int(h * 0.3)))
        arm_length = int(w_main * 2)
        # 使用自动识别的主题色
        theme_rgb = palette.get_rgb_by_code(main_color_code)

        # 生成左臂：仅主题色线条为主体，其余为背景（无A01）
        left_arm = np.full((h, arm_length, 3), 255, np.uint8)
        # 1. 先把整个左臂区域设为背景（True=无A01、纯空白）
        left_mask = np.full((h, arm_length), True)
        y_start = h // 2 - arm_height // 2
        # 2. 仅把臂线条部分设为主体（False=填充主题色）
        left_mask[y_start:y_start + arm_height, :] = False  # 臂主体
        left_mask[y_start - 2:y_start, 0:4] = False  # 臂小凸起
        # 3. 给臂线条上主题色
        left_arm[y_start:y_start + arm_height, :] = theme_rgb
        left_arm[y_start - 2:y_start, 0:4] = theme_rgb

        # 生成右臂：仅主题色线条为主体，其余为背景（无A01）
        right_arm = np.full((h, arm_length, 3), 255, np.uint8)
        # 1. 先把整个右臂区域设为背景（True=无A01、纯空白）
        right_mask = np.full((h, arm_length), True)
        # 2. 仅把臂线条部分设为主体（False=填充主题色）
        right_mask[y_start:y_start + arm_height, :] = False
        slot_x = arm_length - 3 - 5
        right_mask[y_start:y_start + 2, slot_x:slot_x + 5] = True  # 槽位设为背景
        # 3. 给臂线条上主题色
        right_arm[y_start:y_start + arm_height, :] = theme_rgb
        right_arm[y_start:y_start + 2, slot_x:slot_x + 5] = 255

        # 合并图案和掩码（主体+左右臂）
        final_pattern = np.hstack([left_arm, pattern, right_arm])
        final_mask = np.hstack([left_mask, bg_mask, right_mask])
        return final_pattern, final_mask

    @staticmethod
    def switch_cover(pattern, bg_mask):
        req = 24
        h, w = pattern.shape[:2]
        pad_y = (req - h) // 2, (req - h + 1) // 2
        pad_x = (req - w) // 2, (req - w + 1) // 2
        pattern = np.pad(pattern, (pad_y, pad_x, (0, 0)), constant_values=255)
        bg_mask = np.pad(bg_mask, (pad_y, pad_x), constant_values=True)
        cx, cy = req // 2, req // 2
        pattern[cy - 9:cy + 9, cx - 9:cx + 9] = 255
        bg_mask[cy - 9:cy + 9, cx - 9:cx + 9] = True
        return pattern, bg_mask


# ==============================================
# 5. 工具4：PDF导出器（Exporter）
# ✅ 核心修改：移除黑色辅助线 + 所有文本改为英文
# ==============================================
class Exporter:
    def __init__(self, processor, palette):
        self.processor = processor
        self.palette = palette

    def export_pdf(self, pixel_mat, bg_mask, save_path):
        h, w = pixel_mat.shape[:2]
        plt.figure(figsize=(w / 2, h / 2), dpi=100)
        ax = plt.gca()
        ax.invert_yaxis()
        ax.set_aspect('equal')

        # ✅ 关键修改：移除黑色辅助线（注释/删除grid相关代码）
        # ax.grid(True, lw=1, color='black')  # 删掉这行，彻底移除网格线
        ax.set_facecolor('white')  # 背景纯空白

        # 隐藏坐标轴（可选，让PDF更干净）
        ax.axis('off')

        for y in range(h):
            for x in range(w):
                # 背景（含系带/两臂背后、外部背景）→ 彻底跳过，无A01、纯空白
                if bg_mask[y, x]:
                    continue
                # 主体区域（含主图内部白色、主题色线条）→ 正常匹配填充+标注
                rgb = tuple(pixel_mat[y, x])
                code = self.processor.match_color(rgb)
                if not code:
                    continue
                bead_rgb = self.palette.get_rgb_by_code(code)
                plt.fill_between([x, x + 1], y, y + 1, color=np.array(bead_rgb) / 255)
                plt.text(x + 0.5, y + 0.5, code, ha="center", va="center", fontsize=8)

        # ✅ 标题改为英文
        plt.title(f"Size: {w}×{h} beads")
        plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor='white')
        plt.close()
        print(f"✅ Generated: {save_path}")


# ==============================================
# 6. 辅助函数：豆量统计（文本改为英文）
# ==============================================
def count_beads(mat, bg_mask, processor):
    color_count = {}
    h, w = mat.shape[:2]
    for y in range(h):
        for x in range(w):
            # 仅统计主体（bg_mask=False），背景/系带/两臂背后不统计
            if bg_mask[y, x]:
                continue
            code = processor.match_color(tuple(mat[y, x]))
            if code:
                color_count[code] = color_count.get(code, 0) + 1
    return dict(sorted(color_count.items(), key=lambda x: x[1], reverse=True))


# ==============================================
# 7. 主程序（所有打印信息改为英文）
# ==============================================
from flask import Flask, render_template, request, jsonify, send_from_directory
import os

# 初始化 Flask 应用
app = Flask(__name__)

# 配置静态资源和上传路径
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 实例化类目 (BeadPalette, ImageProcessor 等)
palette = BeadPalette("artkal_a.csv")
processor = ImageProcessor(palette)
exporter = Exporter(processor, palette)
template_gen = TemplateGenerator()


# 路由 1: 访问主页
@app.route('/')
def index():
    return render_template('交互.html')


# 路由 2: 处理图片生成的接口
@app.route('/generate', methods=['POST'])
def generate():
    try:
        # --- 输入验证 ---
        if 'image' not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "Empty filename"}), 400

        # 保存图片到 static 供处理
        img_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(img_path)

        # 接收前端选择的模板类型
        template_type = request.form.get('type', 'luggage')

        # --- 调用原有的算法逻辑 ---
        img, bg_mask = processor.load_and_preprocess(img_path)

        # 设定生成 PDF 的保存路径
        pdf_filename = f"output_{template_type}.pdf"
        pdf_path = os.path.join('static', pdf_filename)

        # 根据类型执行对应的逻辑
        if template_type == 'luggage':
            l_img, l_bg = processor.resize_to_template(img, bg_mask, 40, 60)
            l_mat, l_mask = processor.pixelize(l_img, l_bg, 40, 60)
            m_color = processor.get_main_color(l_mat, l_mask)
            final, f_mask = template_gen.luggage_tag(l_mat, l_mask, palette, m_color)
            exporter.export_pdf(final, f_mask, pdf_path)

        # (此处可继续添加 cable 和 switch 的判断逻辑)

        # 返回 JSON 结果给前端 (实现 Great interface 交互 [cite: 27, 47])
        return jsonify({
            "success": True,
            "pdf_url": f"/static/{pdf_filename}",
            "message": "Success! Template generated."
        })

    except Exception as e:
        # 错误处理：返回错误信息给前端
        return jsonify({"error": str(e)}), 500


# 启动服务器
if __name__ == '__main__':
    # 运行后在浏览器打开 http://127.0.0.1:5000
    app.run(debug=True, port=5000)

    CSV_PATH = "artkal_a.csv"
    IMG_PATH = "static/test4.jpg"

    # 初始化组件
    palette = BeadPalette(CSV_PATH)
    processor = ImageProcessor(palette)
    exporter = Exporter(processor, palette)
    template = TemplateGenerator()

    # 预处理图片
    img, bg_mask = processor.load_and_preprocess(IMG_PATH)

    # --------------------------
    # 1. 生成行李牌（Luggage Tag）
    # --------------------------
    luggage_img, luggage_bg = processor.resize_to_template(img, bg_mask, 40, 60)
    luggage_mat, luggage_mask = processor.pixelize(luggage_img, luggage_bg, 40, 60)
    # 自动识别主体最多颜色作为主题色
    main_color = processor.get_main_color(luggage_mat, luggage_mask)
    # 使用主题色生成行李牌
    luggage_final, luggage_mask_final = template.luggage_tag(luggage_mat, luggage_mask, palette, main_color)
    exporter.export_pdf(luggage_final, luggage_mask_final, "Luggage_Tag_40x60.pdf")
    luggage_count = count_beads(luggage_final, luggage_mask_final, processor)
    print("\n📦 Luggage Tag - Bead Count:")
    for code, num in luggage_count.items():
        print(f"Color Code {code}: {num} beads")

    # --------------------------
    # 2. 生成数据线整理器（Cable Organizer）
    # --------------------------
    w_img, h_img = img.size
    max_size = 20
    ratio = min(max_size / w_img, max_size / h_img)
    cable_w = max(10, int(w_img * ratio))
    cable_h = max(10, int(h_img * ratio))
    cable_img, cable_bg = processor.resize_to_template(img, bg_mask, cable_w, cable_h)
    cable_mat, cable_mask = processor.pixelize(cable_img, cable_bg, cable_w, cable_h)
    # 使用相同主题色生成数据线整理器
    cable_final, cable_mask_final = template.cable_organizer(cable_mat, cable_mask, palette, main_color)
    exporter.export_pdf(cable_final, cable_mask_final, "Cable_Organizer.pdf")
    cable_count = count_beads(cable_final, cable_mask_final, processor)
    print("\n📦 Cable Organizer - Bead Count:")
    for code, num in cable_count.items():
        print(f"Color Code {code}: {num} beads")

    # --------------------------
    # 3. 生成开关框（Switch Cover）
    # --------------------------
    switch_img, switch_bg = processor.resize_to_template(img, bg_mask, 24, 24)
    switch_mat, switch_mask = processor.pixelize(switch_img, switch_bg, 24, 24)
    switch_final, switch_mask_final = template.switch_cover(switch_mat, switch_mask)
    exporter.export_pdf(switch_final, switch_mask_final, "Switch_Cover.pdf")
    switch_count = count_beads(switch_final, switch_mask_final, processor)
    print("\n📦 Switch Cover - Bead Count:")
    for code, num in switch_count.items():
        print(f"Color Code {code}: {num} beads")

    print("\n🎉 All templates generated + bead count completed!")

    if __name__ == '__main__':
        # 这一行确保服务器跑起来
        app.run(debug=True, port=5000)
