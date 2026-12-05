"""Generate the two approved report diagrams from verified implemented flows.

Static thesis figures: PNG for Word and editable vector SVG for later changes.
No model training, application changes, or real-world price execution.
"""
from pathlib import Path
import os

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/report_revision_support/system_diagrams'
OUT.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as MplPath

INK='#203343'
BLUE='#335f7d'
TEAL='#287d73'
LINE='#8a9aa6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'svg.fonttype':'none'})


def canvas():
    fig,ax=plt.subplots(figsize=(8,11.36))
    fig.subplots_adjust(left=.015,right=.985,bottom=.01,top=.99)
    ax.set_xlim(0,100);ax.set_ylim(0,142);ax.axis('off')
    return fig,ax


def text(ax,x,y,s,size=13,bold=False,color=INK,ha='center',rotation=0,background=False):
    return ax.text(x,y,s,ha=ha,va='center',fontsize=size,fontweight='bold' if bold else 'normal',
                   color=color,linespacing=1.3,rotation=rotation,zorder=5,
                   bbox={'facecolor':'white','edgecolor':'none','pad':1.5} if background else None)


def box(ax,x,y,w,h,title,body='',fill='#f4f7fa',stroke=BLUE):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=1.1',
                 facecolor=fill,edgecolor=stroke,linewidth=1.1,zorder=2))
    if body:
        lines=len(body.splitlines())
        text(ax,x+w/2,y+h*.76,title,13,True)
        text(ax,x+w/2,y+h*(.34 if lines>1 else .32),body,11.7)
    else:text(ax,x+w/2,y+h/2,title,13,True)


def edge(ax,points,label=None,label_xy=None,dashed=False,both=False,color=BLUE):
    path=MplPath(points,[MplPath.MOVETO]+[MplPath.LINETO]*(len(points)-1))
    ax.add_patch(FancyArrowPatch(path=path,arrowstyle='<->' if both else '-|>',
                 mutation_scale=12,linewidth=1.25,linestyle=(0,(4,3)) if dashed else '-',
                 color=color,zorder=3,capstyle='round',joinstyle='round'))
    if label:text(ax,*label_xy,label,10.2,color=color,background=True)


def panel(ax,x,y,w,h,title):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.35,rounding_size=1.4',
                 facecolor='white',edgecolor='#c2cdd5',linewidth=1,zorder=0))
    text(ax,x+2,y+h-3,title,13,True,ha='left')


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=300,facecolor='white')
    fig.savefig(OUT/(name+'.svg'),facecolor='white')
    plt.close(fig)


def architecture():
    fig,ax=canvas()
    panel(ax,1,90,98,51,'A  CHUẨN BỊ DỮ LIỆU VÀ HUẤN LUYỆN')
    for x,title,body in [(5,'M5','Lượng bán, giá, lịch'),(36,'UCI','Giao dịch bán lẻ'),(67,'Lazada','Dữ liệu khảo sát riêng')]:
        box(ax,x,122,28,11,title,body,fill='#edf3f7')
        edge(ax,[(x+14,122),(x+14,117)])
    box(ax,5,105,90,12,'Xử lý dữ liệu theo nguồn và chia tập theo thời gian',
        'Đầu ra: dữ liệu hợp lệ, đặc trưng, train / validation / test')
    for x,title,body in [(5,'Dữ liệu vận hành','Chuỗi tuần M5'),
                         (36,'Khối thực nghiệm','Transformer / baseline\nChỉ số và biểu đồ'),
                         (67,'Mô hình phục vụ','Học ARIMAX M5 và PPO\nLưu tham số, miền giá')]:
        box(ax,x,92,28,10,title,body,fill='#edf5f2' if x!=36 else '#f4f7fa',stroke=TEAL if x!=36 else BLUE)
        edge(ax,[(x+14,105),(x+14,102)])

    panel(ax,1,17,98,69,'B  ỨNG DỤNG VÀ SUY LUẬN')
    text(ax,50,77,'NGƯỜI DÙNG',13,True)
    edge(ax,[(50,74.5),(50,71)],both=True)
    box(ax,35,60,30,11,'Giao diện cửa hàng','Chọn sản phẩm, tuần\nXem và xác nhận giá')
    box(ax,35,40,30,12,'Backend ứng dụng','Tiếp nhận yêu cầu\nĐọc dữ liệu, lưu phản hồi')
    edge(ax,[(50,60),(50,52)],'Yêu cầu / kết quả',(50,56),both=True)
    box(ax,5,20,29,14,'Cơ sở dữ liệu SQL','Danh mục, giá, lượng bán\nLịch sử và phản hồi',stroke=TEAL,fill='#edf5f2')
    box(ax,67,20,28,14,'Dịch vụ mô hình','ARIMAX + hiệu chỉnh β\nLưới giá hoặc PPO',stroke=TEAL,fill='#edf5f2')
    edge(ax,[(35,46),(19.5,46),(19.5,34)],'Đọc / ghi',(24,48.5),both=True)
    edge(ax,[(65,46),(81,46),(81,34)],'Yêu cầu / kết quả',(81,49),both=True)
    # Preparation output is explicitly M5, while research models remain offline.
    edge(ax,[(19,92),(19,88),(.3,88),(.3,27),(5,27)],dashed=True,color=TEAL)
    text(ax,8,70,'Nạp chuỗi\ntuần M5',10.5,color=TEAL,background=True)
    edge(ax,[(81,92),(81,88),(97,88),(97,27),(95,27)],dashed=True,color=TEAL)
    text(ax,91,70,'Nạp mô hình\nđã huấn luyện',10.5,color=TEAL,background=True)
    text(ax,50,9,'Đầu ra: giá đề xuất, lượng bán dự báo, doanh thu dự kiến',12,True)
    text(ax,50,3.5,'Người dùng xác nhận lưu giá; phản hồi được lưu cho các kỳ sau.',11)
    save(fig,'system_architecture')


def data_flow():
    fig,ax=canvas()
    text(ax,24,139,'A  CHUẨN BỊ VÀ HỌC MÔ HÌNH',12,True)
    text(ax,75,139,'B  XỬ LÝ YÊU CẦU ĐỊNH GIÁ M5',12,True)
    left=5;right=55;w=39
    box(ax,left,121,w,13,'Dữ liệu đầu vào','M5: lượng bán, giá và lịch\nUCI / Lazada: nguồn khảo sát')
    box(ax,left,96,w,17,'1  Xử lý theo từng nguồn','Kiểm tra hợp lệ, gộp thời gian\nChia tập và tạo đặc trưng\nĐầu ra: dữ liệu cho mô hình')
    box(ax,left,72,w,16,'Dữ liệu sau xử lý','Các tập train / validation / test\nLịch sử tuần M5 nạp vào SQL',stroke=TEAL,fill='#edf5f2')
    box(ax,left,47,w,17,'2  Huấn luyện và đánh giá','Train để ước lượng tham số\nValidation để chọn cấu hình\nTest chỉ để đánh giá')
    box(ax,left,23,w,16,'Mô hình và cấu hình phục vụ','ARIMAX, chuẩn hóa, miền giá\nChính sách PPO đã huấn luyện',stroke=TEAL,fill='#edf5f2')
    for top,bottom,label in [(121,113,'Dữ liệu gốc'),(96,88,'Panel và đặc trưng'),
                              (72,64,'Dữ liệu chia tập'),(47,39,'Bộ tham số và chính sách')]:
        edge(ax,[(24.5,top),(24.5,bottom)],label,(24.5,(top+bottom)/2))

    box(ax,right,121,w,13,'Yêu cầu đầu vào','Sản phẩm, cửa hàng, tuần t\nPhương án giá; giá hiện tại')
    box(ax,right,96,w,17,'3  Tạo đầu vào suy luận','Lấy lịch sử trước tuần t\nGhép phản hồi hợp lệ đã lưu\nChọn mô hình đúng chuỗi')
    box(ax,right,72,w,16,'4  Kiểm tra và hiệu chỉnh','Kiểm tra lịch sử, mô hình, giá\nHiệu chỉnh β khi đủ phản hồi')
    box(ax,right,47,w,17,'5  Dự báo và lựa chọn giá','Lưới: so doanh thu các giá\nPPO: chọn giá → ARIMAX chấm')
    box(ax,right,23,w,16,'Kết quả đầu ra','Giá đề xuất, lượng bán dự báo\nDoanh thu dự kiến, miền giá',stroke=TEAL,fill='#edf5f2')
    box(ax,right,1.5,w,13,'6  Ghi nhận sau quyết định','Lưu giá do người dùng chọn\nLưu giá và lượng bán đã quan sát',stroke=TEAL,fill='#edf5f2')
    for top,bottom,label in [(121,113,'Thông tin yêu cầu'),(96,88,'Đầu vào đã ghép'),
                              (72,64,'Trạng thái và miền giá'),(47,39,'Đề xuất và thông tin so sánh'),
                              (23,14.5,'Người dùng nhập / xác nhận')]:
        edge(ax,[(74.5,top),(74.5,bottom)],label,(74.5,(top+bottom)/2))
    edge(ax,[(44,80),(48,80),(48,104.5),(55,104.5)],dashed=True,color=TEAL)
    text(ax,48.5,92,'Lịch sử < t',9.5,color=TEAL,rotation=90,background=True)
    edge(ax,[(44,31),(51,31),(51,80),(55,80)],dashed=True,color=TEAL)
    text(ax,50.7,54,'Mô hình đã lưu',9.5,color=TEAL,rotation=90,background=True)
    edge(ax,[(94,8),(98,8),(98,104.5),(94,104.5)],dashed=True,color=TEAL)
    text(ax,98,55,'Phản hồi lưu trong SQL, dùng cho yêu cầu kỳ sau',9.5,color=TEAL,rotation=90,background=True)
    text(ax,24.5,12,'Đầu vào không hợp lệ → thông báo.\nUCI: nhánh dự báo lượng bán.\nLazada: khảo sát riêng.',10.6)
    save(fig,'system_data_flow')


if __name__=='__main__':
    architecture();data_flow()
    print(OUT)
