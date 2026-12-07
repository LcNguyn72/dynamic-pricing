"""Export the separate change record as editable Word tables and an embedded figure.

Uses the Python standard library only; never changes nhom02.docx.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from xml.etree import ElementTree as E
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT/'output/report_revision_support'
EVIDENCE = SUPPORT/'revision_20261206'
OUTPUT = SUPPORT/'thay_doi_bao_cao_20261206.docx'
NS = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
      'wp':'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing',
      'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
      'pic':'http://schemas.openxmlformats.org/drawingml/2006/picture'}
for prefix, uri in NS.items():
    E.register_namespace(prefix,uri)


def el(parent, name, text=None, **attrs):
    prefix, local = name.split(':')
    node = E.SubElement(parent,'{'+NS[prefix]+'}'+local,
                        {'{'+NS[k.split(':')[0]]+'}'+k.split(':')[1]:str(v) if v is not None else ''
                         for k,v in attrs.items()})
    if text is not None:
        node.text = str(text)
    return node


def node(parent, name, text=None, **attrs):
    return el(parent,name,text,**{'w:'+key:value for key,value in attrs.items()})


def paragraph(parent, text='', *, bold=False, size=26, align='both', keep=False,
              before=0, after=100, page=False, italic=False):
    p = node(parent,'w:p')
    props = node(p,'w:pPr')
    node(props,'w:jc',val=align)
    node(props,'w:spacing',before=before,after=after,line=270,lineRule='auto')
    node(props,'w:widowControl')
    if keep:
        node(props,'w:keepNext')
    if page:
        node(props,'w:pageBreakBefore')
    run = node(p,'w:r')
    rp = node(run,'w:rPr')
    node(rp,'w:rFonts',ascii='Times New Roman',hAnsi='Times New Roman',eastAsia='Times New Roman',cs='Times New Roman')
    node(rp,'w:sz',val=size)
    node(rp,'w:szCs',val=size)
    node(rp,'w:lang',val='vi-VN')
    if bold:
        node(rp,'w:b')
    if italic:
        node(rp,'w:i')
    t = node(run,'w:t',text)
    t.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
    return p


def table(parent, rows, widths):
    tbl = node(parent,'w:tbl')
    props = node(tbl,'w:tblPr')
    node(props,'w:tblW',w=sum(widths),type='dxa')
    node(props,'w:tblLayout',type='fixed')
    borders = node(props,'w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        node(borders,'w:'+edge,val='single',sz=4,color='808080')
    margins = node(props,'w:tblCellMar')
    for edge in ['top','bottom']:
        node(margins,'w:'+edge,w=75,type='dxa')
    for edge in ['left','right']:
        node(margins,'w:'+edge,w=90,type='dxa')
    grid = node(tbl,'w:tblGrid')
    for width in widths:
        node(grid,'w:gridCol',w=width)
    for i,row in enumerate(rows):
        tr = node(tbl,'w:tr')
        pr = node(tr,'w:trPr')
        node(pr,'w:cantSplit')
        if i==0:
            node(pr,'w:tblHeader')
        for j,value in enumerate(row):
            tc = node(tr,'w:tc')
            props = node(tc,'w:tcPr')
            node(props,'w:tcW',w=widths[j],type='dxa')
            node(props,'w:vAlign',val='center')
            if i==0:
                node(props,'w:shd',fill='E8EDF2',val='clear')
            paragraph(tc,value,bold=i==0,size=24,align='left' if j==0 else 'center',after=0)
    paragraph(parent,'',size=8,after=0)


def picture(parent, image):
    width,height = struct.unpack('>II',image.read_bytes()[16:24])
    cx = 5_940_000  # 16.5 cm usable width on A4.
    cy = round(cx*height/width)
    p = node(parent,'w:p')
    props = node(p,'w:pPr')
    node(props,'w:jc',val='center')
    node(props,'w:keepNext')
    run = node(p,'w:r')
    drawing = node(run,'w:drawing')
    inline = E.SubElement(drawing,'{'+NS['wp']+'}inline',{'distT':'0','distB':'0','distL':'0','distR':'0'})
    E.SubElement(inline,'{'+NS['wp']+'}extent',{'cx':str(cx),'cy':str(cy)})
    E.SubElement(inline,'{'+NS['wp']+'}docPr',{'id':'1','name':'Lazada output activation ablation',
        'descr':'MAE và RMSE trên 489 mẫu, so sánh Softplus, tuyến tính và dự báo 0; thanh sai số là độ lệch chuẩn qua năm seed.'})
    graphic = E.SubElement(inline,'{'+NS['a']+'}graphic')
    data = E.SubElement(graphic,'{'+NS['a']+'}graphicData',{'uri':NS['pic']})
    pic = E.SubElement(data,'{'+NS['pic']+'}pic')
    nv = E.SubElement(pic,'{'+NS['pic']+'}nvPicPr')
    E.SubElement(nv,'{'+NS['pic']+'}cNvPr',{'id':'0','name':image.name})
    E.SubElement(nv,'{'+NS['pic']+'}cNvPicPr')
    fill = E.SubElement(pic,'{'+NS['pic']+'}blipFill')
    E.SubElement(fill,'{'+NS['a']+'}blip',{'{'+NS['r']+'}embed':'rIdImage'})
    stretch = E.SubElement(fill,'{'+NS['a']+'}stretch')
    E.SubElement(stretch,'{'+NS['a']+'}fillRect')
    shape = E.SubElement(pic,'{'+NS['pic']+'}spPr')
    transform = E.SubElement(shape,'{'+NS['a']+'}xfrm')
    E.SubElement(transform,'{'+NS['a']+'}off',{'x':'0','y':'0'})
    E.SubElement(transform,'{'+NS['a']+'}ext',{'cx':str(cx),'cy':str(cy)})
    geometry = E.SubElement(shape,'{'+NS['a']+'}prstGeom',{'prst':'rect'})
    E.SubElement(geometry,'{'+NS['a']+'}avLst')


def content(parent, text, image=None):
    lines = text.splitlines()
    i = 0
    while i<len(lines):
        line = lines[i].strip()
        if not line:
            i+=1
            continue
        if ' | ' in line:
            rows = []
            while i<len(lines) and ' | ' in lines[i]:
                rows.append([c.strip() for c in lines[i].split('|')]);i+=1
            table(parent,rows,[2040,1760,2777,2777])
            continue
        if image and line.startswith('Chú thích dưới hình:'):
            picture(parent,image)
            paragraph(parent,line.removeprefix('Chú thích dưới hình:').strip(),size=23,italic=True,align='center')
        else:
            technical = line.startswith(('- PNG','- SVG','- PDF','- Số liệu','Code gen','Lệnh gen','Đường dẫn'))
            paragraph(parent,line,size=18 if technical else 26,align='left' if technical else 'both',
                      after=25 if technical else 100)
        i+=1


def xml(root):
    return E.tostring(root,encoding='utf-8',xml_declaration=True)


def main():
    original = ROOT/'nhom02.docx'
    original_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    records_path = EVIDENCE/'change_records.json'
    records = json.loads(records_path.read_text())
    with ZipFile(original) as z:
        source = E.fromstring(z.read('word/document.xml'))
    ols_rows = None
    for tbl in source.findall('.//w:tbl',NS):
        if '333,726' in ''.join(n.text or '' for n in tbl.findall('.//w:t',NS)):
            ols_rows = [[''.join(n.text or '' for n in c.findall('.//w:t',NS))
                         for c in r.findall('w:tc',NS)] for r in tbl.findall('w:tr',NS)]
    if ols_rows is None:
        raise ValueError('Cannot recover original OLS table for diagnostic change')
    document = E.Element('{'+NS['w']+'}document')
    body = node(document,'w:body')
    paragraph(body,'BẢN GHI THAY ĐỔI BÁO CÁO',bold=True,size=32,align='center',keep=True,after=100)
    paragraph(body,'Nội dung đề xuất theo nhận xét · Bản riêng để đối chiếu và áp dụng',size=23,align='center',after=240,keep=True)
    image = EVIDENCE/'figures/lazada_output_activation_ablation.png'
    for i,record in enumerate(records):
        paragraph(body,f"Tag: [{record['tag']}] — {record['id']}",bold=True,size=28,align='left',
                  keep=True,page=i>0,after=180)
        for label,value in [('Vị trí',record['vi_tri']),('Hiện tại',record['hien_tai'])]:
            paragraph(body,label+':',bold=True,align='left',keep=True,before=80,after=60)
            content(body,value)
        paragraph(body,'Nội dung:',bold=True,align='left',keep=True,before=80,after=60)
        text = record.get('sau_khi_sua',record.get('noi_dung',''))
        content(body,text,image if 'figures/lazada_output_activation_ablation.png' in record['bang_chung'] else None)
        if record.get('embed_ols_table'):
            paragraph(body,'Kiểm tra đầu ra OLS được bàn giao và hai quy tắc tham chiếu trên cùng 172 quan sát',
                      bold=True,size=24,align='center',keep=True,before=120)
            table(body,ols_rows,[2834,1133,1303,1417,1303,1364])
    section = node(body,'w:sectPr')
    el(section,'w:footerReference',**{'w:type':'default','r:id':'rIdFooter'})
    node(section,'w:pgSz',w=11906,h=16838)
    node(section,'w:pgMar',top=1134,right=1134,bottom=1134,left=1417,header=500,footer=500,gutter=0)
    footer = E.Element('{'+NS['w']+'}ftr')
    p = paragraph(footer,'',align='center',size=22,after=0)
    field = node(p,'w:fldSimple',instr='PAGE')
    node(node(field,'w:r'),'w:t','1')
    rel_ns = 'http://schemas.openxmlformats.org/package/2006/relationships'
    rels = E.Element('Relationships',xmlns=rel_ns)
    for rid,kind,target in [('rIdImage','image','media/lazada_ablation.png'),('rIdFooter','footer','footer1.xml')]:
        E.SubElement(rels,'Relationship',{'Id':rid,'Type':NS['r']+'/'+kind,'Target':target})
    root_rels = E.Element('Relationships',xmlns=rel_ns)
    E.SubElement(root_rels,'Relationship',{'Id':'rId1','Type':NS['r']+'/officeDocument','Target':'word/document.xml'})
    types = E.Element('Types',xmlns='http://schemas.openxmlformats.org/package/2006/content-types')
    for ext,mime in [('rels','application/vnd.openxmlformats-package.relationships+xml'),('xml','application/xml'),('png','image/png')]:
        E.SubElement(types,'Default',{'Extension':ext,'ContentType':mime})
    for name,mime in [('document','application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'),
                      ('footer1','application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml')]:
        E.SubElement(types,'Override',{'PartName':'/word/'+name+'.xml','ContentType':mime})
    with ZipFile(OUTPUT,'w',ZIP_DEFLATED) as z:
        for name,root in [('[Content_Types].xml',types),('_rels/.rels',root_rels),('word/document.xml',document),
                          ('word/_rels/document.xml.rels',rels),('word/footer1.xml',footer)]:
            z.writestr(name,xml(root))
        z.write(image,'word/media/lazada_ablation.png')
    with ZipFile(OUTPUT) as z:
        assert z.testzip() is None
        saved = E.fromstring(z.read('word/document.xml'))
        assert len(saved.findall('.//w:tbl',NS))==2
        assert len(saved.findall('.//w:drawing',NS))==1
        all_text = ''.join(t.text or '' for t in saved.findall('.//w:t',NS))
        for item in records:
            assert f"Tag: [{item['tag']}] — {item['id']}" in all_text
        assert z.read('word/media/lazada_ablation.png')==image.read_bytes()
    assert hashlib.sha256(original.read_bytes()).hexdigest()==original_hash
    verification = {'passed':True,'path':str(OUTPUT),'change_records':len(records),'editable_tables':2,
        'embedded_images':1,'required_fields':['Tag','Vị trí','Hiện tại','Nội dung'],
        'source_records_sha256':hashlib.sha256(records_path.read_bytes()).hexdigest(),
        'original_docx_unchanged':True,'original_docx_sha256':original_hash,
        'output_sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest()}
    (EVIDENCE/'docx_export_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(f'Created {OUTPUT}: {len(records)} records, 2 editable tables, 1 embedded image',flush=True)


if __name__ == '__main__':
    main()
