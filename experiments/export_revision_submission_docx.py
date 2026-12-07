"""Create a concise submission report; preserve the thesis and detailed change log."""
from __future__ import annotations

import hashlib
import json
from xml.etree import ElementTree as E
from zipfile import ZipFile, ZIP_DEFLATED

from export_report_revision_docx import ROOT, SUPPORT, EVIDENCE, NS, el, node, paragraph, table, picture, xml

OUTPUT = SUPPORT / 'bao_cao_giai_trinh_chinh_sua_20261206.docx'


def main():
    protected = [ROOT / 'nhom02.docx', SUPPORT / 'thay_doi_bao_cao_20261206.txt',
                 SUPPORT / 'thay_doi_bao_cao_20261206.docx']
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    doc = E.Element('{' + NS['w'] + '}document')
    body = node(doc, 'w:body')

    def p(text, **kwargs):
        return paragraph(body, text, size=26, after=110, **kwargs)

    def heading(text, location, page=False):
        paragraph(body, text, bold=True, size=28, align='left', keep=True,
                  before=150, after=90, page=page)
        paragraph(body, 'Vị trí hiệu chỉnh: ' + location, size=23, italic=True,
                  align='left', keep=True, after=120)

    paragraph(body, 'BÁO CÁO GIẢI TRÌNH VÀ CHỈNH SỬA', bold=True,
              size=32, align='center', keep=True, after=100)
    paragraph(body, 'Theo các nhận xét về phương pháp và kết quả thực nghiệm',
              size=25, align='center', keep=True, after=200)
    p('Báo cáo tổng hợp nội dung hiệu chỉnh theo năm nhóm nhận xét, kết quả thực nghiệm bổ sung và căn cứ đối chiếu. Các vị trí dẫn chiếu sử dụng số mục, bảng của bản báo cáo hiện tại.')

    heading('1. Đối chứng hàm kích hoạt đầu ra trên Lazada theo ngày',
            'Mục 6.7.2 và Bảng 6.14; bổ sung bảng và hình đối chứng bên cạnh kết quả gốc tại Bảng 6.15.')
    p('Thực nghiệm bổ sung so sánh Softplus với đầu ra tuyến tính trên thang z-score của log(1 + lượng bán), sử dụng cùng 489 quan sát kiểm thử của 136 SKU. Mỗi cấu hình LSTM và Transformer được chạy với năm seed, giữ nguyên đặc trưng, kiến trúc và cấu hình huấn luyện. Chỉ tập Train được dùng để tính tham số chuẩn hóa và cập nhật trọng số; tập Validation được dùng để chọn epoch. Dự báo được hoàn nguyên về lượng bán và chặn dưới tại 0.')
    paragraph(body, 'Bảng 1. Kết quả đối chứng hàm kích hoạt đầu ra trên Lazada',
              bold=True, size=24, align='center', keep=True, after=100)
    table(body, [
        ['Phương pháp', 'Đầu ra', 'MAE', 'RMSE'],
        ['Luôn dự báo 0', '—', '0,286', '0,814'],
        ['LSTM', 'Softplus', '0,832 ± 0,311', '1,692 ± 0,969'],
        ['LSTM', 'Tuyến tính', '0,484 ± 0,191', '1,047 ± 0,441'],
        ['Transformer', 'Softplus', '0,339 ± 0,025', '0,669 ± 0,014'],
        ['Transformer', 'Tuyến tính', '0,355 ± 0,036', '0,782 ± 0,124'],
    ], [2200, 1700, 2727, 2727])
    paragraph(body, 'Đơn vị: sản phẩm/ngày. Các cấu hình mạng được trình bày dưới dạng trung bình ± độ lệch chuẩn mẫu qua năm seed. Tỷ lệ nhãn kiểm thử bằng 0 là 81,80%.',
              size=23, italic=True, after=140)
    p('Đầu ra tuyến tính loại bỏ ràng buộc không âm của Softplus trên nhãn chuẩn hóa. Với LSTM, thay đổi này làm giảm cả MAE và RMSE; với Transformer, hai chỉ số đều tăng. Cả hai cấu hình tuyến tính có MAE cao hơn tham chiếu luôn dự báo 0, trong khi Transformer tuyến tính có RMSE thấp hơn tham chiếu này. Vì vậy, kết quả cho thấy ảnh hưởng của hàm đầu ra phụ thuộc vào kiến trúc và chỉ số đánh giá; chưa đủ cơ sở khẳng định mạng đã học tốt toàn bộ phân phối thưa. Bảng 6.15 được giữ nguyên và kết quả đối chứng được trình bày riêng.')

    paragraph(body, 'Minh họa kết quả đối chứng', bold=True, size=28,
              align='left', keep=True, page=True, after=120)
    image = EVIDENCE / 'figures/lazada_output_activation_ablation.png'
    picture(body, image)
    paragraph(body, 'Hình 1. Ảnh hưởng của hàm kích hoạt đầu ra đến MAE và RMSE trên Lazada. Cột thể hiện trung bình, thanh sai số thể hiện ±1 độ lệch chuẩn mẫu qua năm seed; đường nét đứt là tham chiếu luôn dự báo 0.',
              size=23, italic=True, align='center', after=150)
    p('Hình 1 cho thấy mức cải thiện rõ hơn ở LSTM khi bỏ Softplus, còn Transformer không cải thiện trong đối chứng này. Chênh lệch giữa hai kiến trúc cũng cho thấy việc loại bỏ ràng buộc đầu ra không tự bảo đảm sai số thấp hơn tham chiếu trên mọi chỉ số.')

    heading('2. Làm rõ vai trò của đầu ra OLS Lazada kỳ ba ngày',
            'Mục 2.5.1 và Mục 6.7.1, Bảng 6.13.')
    p('Nội dung hiệu chỉnh phân biệt bộ dự báo OLS được bàn giao với các mô hình do nhóm huấn luyện. Bảng 6.13 được giữ tại Mục 6.7.1 với vai trò kiểm tra đầu ra trên cùng 172 quan sát, kèm hai quy tắc tham chiếu; kết quả này không được dùng để xếp hạng cùng các mô hình có quy trình huấn luyện được xác định.')
    p('Các tài liệu còn lưu chưa xác định đầy đủ công thức hồi quy, cách chia tập và quy trình fit của OLS tạo ra bộ dự báo này. Do đó, RMSE 333,726 và R² = −51,477 chỉ phản ánh sai số của đầu ra bàn giao. Kiểm tra từng quan sát cho thấy một dự báo 4.347,485, trong khi thực tế bằng 3, đóng góp 98,53% tổng bình phương sai số. Nội dung diễn giải được điều chỉnh để không quy kết nguyên nhân cho rò rỉ dữ liệu, biến xu hướng hoặc phép hoàn nguyên log khi chưa có bằng chứng về quy trình fit.')

    heading('3. Làm rõ sự khác biệt về đặc trưng đầu vào',
            'Bảng 3.6 và Bảng 6.14.', page=True)
    p('Phần mô tả đầu vào được tách theo bộ dữ liệu và kiến trúc thực tế. Ở cấu hình Transformer dùng cho UCI, các kênh sự kiện, SNAP và khuyến mãi là hằng 0; trên M5, sự kiện và SNAP có dữ liệu, còn kênh khuyến mãi là hằng 0. Các kênh hằng không bổ sung thông tin quan sát, nhưng chưa có đối chứng để kết luận về ảnh hưởng của chúng đến kết quả.')
    p('Đối với Lazada theo ngày, mạng sử dụng cửa sổ lịch sử gồm hai kênh lượng bán và giá, cùng sáu đặc trưng phụ trợ, không sử dụng các kênh sự kiện giả bằng 0. XGBoost mã hóa 140 SKU bằng One-Hot, tạo tổng cộng 160 chiều đầu vào; LSTM và Transformer mã hóa cùng thông tin SKU bằng Embedding 8 chiều. Vì vậy, các bảng kết quả được diễn giải là so sánh các cấu hình hoàn chỉnh, chưa tách riêng ảnh hưởng của kiến trúc hay cách mã hóa SKU.')

    heading('4. Làm rõ chuẩn hóa, huấn luyện lại và rủi ro ngoại suy giá',
            'Mục 3.2.2, Mục 6.2.1 và quy trình đối sánh tại Mục 6.6.')
    p('Quy trình được mô tả chính xác theo từng lượt đánh giá. Ở khảo sát ban đầu, tham số chuẩn hóa được tính trên Train và giữ cố định khi huấn luyện lại trọng số trên Train + Validation sau khi chọn cấu hình. Việc huấn luyện lại này không đồng nghĩa với sử dụng dữ liệu Test. Trong lượt đối sánh mở rộng tại Mục 6.6, cả tham số chuẩn hóa và trọng số đều chỉ được ước lượng trên Train, còn Validation dùng để lựa chọn mô hình. Đối chiếu lại tham số chuẩn hóa trên 29.069 chuỗi M5 và 3.387 chuỗi UCI xác nhận quy tắc tính từ Train.')
    p('Phần giải thích sai số cực lớn được điều chỉnh theo bằng chứng: giá ngoài miền Train có thể tạo giá trị chuẩn hóa lớn và phép hoàn nguyên từ thang log có thể khuếch đại dự báo. Đây là rủi ro ngoại suy, chưa đủ căn cứ xác định nguyên nhân của từng dự báo cực lớn ở lượt cũ. Các chỉ số hiện có không được mô tả là đã áp dụng clipping giá. Miền giá hỗ trợ từ Train được phân biệt rõ với giá quan sát dùng khi đánh giá dự báo và được dùng để giới hạn hành động trong bài toán định giá.')

    heading('5. Giải thích chênh lệch số chuỗi M5 giữa dự báo và định giá',
            'Mục 6.6.1, Bảng 6.9 và Mục 6.6.2, Bảng 6.10.')
    p('Đối chiếu trạng thái từng chuỗi xác nhận 18.246 chuỗi có ARIMAX fit đạt, trong đó 18.055 chuỗi đáp ứng thêm điều kiện tạo tập huấn luyện định giá và 191 chuỗi bị loại ở bước này. Toàn bộ 191 chuỗi không có điểm bắt đầu hợp lệ cho một episode huấn luyện dài 20 tuần với 12 tuần giá liên tục, hữu hạn và dương ngay trước đó. Đây là điều kiện bổ sung của bước định giá, không phải số chuỗi ARIMAX fit thất bại. Nội dung hiệu chỉnh nêu rõ quan hệ 18.246 = 18.055 + 191 để thống nhất phạm vi giữa hai phần đánh giá.')

    section = node(body, 'w:sectPr')
    el(section, 'w:footerReference', **{'w:type': 'default', 'r:id': 'rIdFooter'})
    node(section, 'w:pgSz', w=11906, h=16838)
    node(section, 'w:pgMar', top=1134, right=1134, bottom=1134, left=1417,
         header=500, footer=500, gutter=0)
    footer = E.Element('{' + NS['w'] + '}ftr')
    fp = paragraph(footer, '', align='center', size=22, after=0)
    field = node(fp, 'w:fldSimple', instr='PAGE')
    node(node(field, 'w:r'), 'w:t', '1')
    rel_ns = 'http://schemas.openxmlformats.org/package/2006/relationships'
    rels = E.Element('Relationships', xmlns=rel_ns)
    for rid, kind, target in [('rIdImage', 'image', 'media/lazada_ablation.png'),
                              ('rIdFooter', 'footer', 'footer1.xml')]:
        E.SubElement(rels, 'Relationship', {'Id': rid, 'Type': NS['r'] + '/' + kind, 'Target': target})
    root_rels = E.Element('Relationships', xmlns=rel_ns)
    E.SubElement(root_rels, 'Relationship', {'Id': 'rId1', 'Type': NS['r'] + '/officeDocument', 'Target': 'word/document.xml'})
    types = E.Element('Types', xmlns='http://schemas.openxmlformats.org/package/2006/content-types')
    for ext, mime in [('rels', 'application/vnd.openxmlformats-package.relationships+xml'),
                      ('xml', 'application/xml'), ('png', 'image/png')]:
        E.SubElement(types, 'Default', {'Extension': ext, 'ContentType': mime})
    for name, mime in [('document', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'),
                       ('footer1', 'application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml')]:
        E.SubElement(types, 'Override', {'PartName': '/word/' + name + '.xml', 'ContentType': mime})
    with ZipFile(OUTPUT, 'w', ZIP_DEFLATED) as z:
        for name, root in [('[Content_Types].xml', types), ('_rels/.rels', root_rels),
                           ('word/document.xml', doc), ('word/_rels/document.xml.rels', rels),
                           ('word/footer1.xml', footer)]:
            z.writestr(name, xml(root))
        z.write(image, 'word/media/lazada_ablation.png')
    with ZipFile(OUTPUT) as z:
        assert z.testzip() is None
        saved = E.fromstring(z.read('word/document.xml'))
        assert len(saved.findall('.//w:tbl', NS)) == 1
        assert len(saved.findall('.//w:drawing', NS)) == 1
    assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    print(json.dumps({'output': str(OUTPUT), 'tables': 1, 'images': 1,
                      'protected_files_unchanged': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
