"""Restore imported deck's verified literal workbooks and update edited chart cells.

Artifact Tool authors the slide edits. This package repair recovers embedded
Excel files lost during import/export; it never constructs source formula history.
"""
import argparse
from io import BytesIO
import json,posixpath,re
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import xml.etree.ElementTree as ET
from hashlib import sha256

C='http://schemas.openxmlformats.org/drawingml/2006/chart'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
P='http://schemas.openxmlformats.org/package/2006/relationships'
X='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
T='http://schemas.openxmlformats.org/package/2006/content-types'
NS={'c':C,'r':R,'s':X}
ET.register_namespace('c',C);ET.register_namespace('r',R)

def xml(e):return ET.tostring(e,encoding='utf-8',xml_declaration=True)
def chart_rels(name):return posixpath.join(posixpath.dirname(name),'_rels',posixpath.basename(name)+'.rels')
def read_cache(root):
    return [dict(refs=[e.text for e in s.findall('.//c:f',NS)],strings=[e.text for e in s.findall('.//c:strCache/c:pt/c:v',NS)],values=[e.text for e in s.findall('.//c:numCache/c:pt/c:v',NS)],name=s.findtext('c:tx/c:v',namespaces=NS)) for s in root.findall('.//c:ser',NS)]

def update_workbook(data,chart):
    with ZipFile(BytesIO(data)) as z:parts={n:z.read(n) for n in z.namelist()}
    worksheets=[n for n in parts if n.startswith('xl/worksheets/') and n.endswith('.xml')]
    if len(worksheets)!=1:raise ValueError('Expected source literal snapshot with one worksheet')
    for name in worksheets:
        if ET.fromstring(parts[name]).findall('.//s:f',NS):raise ValueError('Source formulas must be preserved; this adapter does not replace them')
    sheet_name=ET.fromstring(parts['xl/workbook.xml']).find('s:sheets/s:sheet',NS).attrib['name']
    sheet=ET.fromstring(parts[worksheets[0]]);table=sheet.find('s:sheetData',NS)
    rows={int(r.attrib['r']):r for r in table};cells={c.attrib['r']:c for r in table for c in r}
    def set_cell(column,row,value,numeric=False):
        address=f'{column}{row}';r=rows.get(row)
        if r is None:r=ET.SubElement(table,f'{{{X}}}row',{'r':str(row)});rows[row]=r
        cell=cells.get(address)
        if cell is None:cell=ET.SubElement(r,f'{{{X}}}c',{'r':address});cells[address]=cell
        for child in list(cell):cell.remove(child)
        if numeric:
            cell.attrib.pop('t',None);ET.SubElement(cell,f'{{{X}}}v').text=value
        else:
            cell.set('t','inlineStr');ss=ET.SubElement(cell,f'{{{X}}}is');ET.SubElement(ss,f'{{{X}}}t').text=value
    for ser in chart.findall('.//c:ser',NS):
        for ref in ser.findall('.//c:strRef',NS)+ser.findall('.//c:numRef',NS):
            formula=ref.find('c:f',NS)
            match=re.fullmatch(r"'([^']+)'!\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)",formula.text or '')
            if not match or match[1]!=sheet_name or match[2]!=match[4]:raise ValueError('Unsupported source chart range')
            numeric=ref.tag==f'{{{C}}}numRef';cache=ref.find('c:numCache' if numeric else 'c:strCache',NS)
            points=cache.findall('c:pt',NS);column=match[2];first=int(match[3])
            if [int(p.attrib['idx']) for p in points]!=list(range(len(points))):raise ValueError('Sparse source cache unsupported')
            for i,p in enumerate(points):set_cell(column,first+i,p.find('c:v',NS).text or '',numeric)
            formula.text=f"'{sheet_name}'!${column}${first}:${column}${first+len(points)-1}"
            if numeric:
                name=ser.findtext('c:tx/c:v',namespaces=NS)
                if name is not None:set_cell(column,1,name)
    dim=sheet.find('s:dimension',NS)
    if dim is not None:dim.set('ref',f'A1:{max(re.match(r"[A-Z]+",k)[0] for k in cells)}{max(rows)}')
    parts[worksheets[0]]=xml(sheet)
    buffer=BytesIO()
    with ZipFile(buffer,'w',ZIP_DEFLATED) as z:
        for name,content in parts.items():z.writestr(name,content)
    return buffer.getvalue()

def repair(source,candidate,output,receipt):
    if output.exists():raise ValueError('New repaired draft required')
    with ZipFile(source) as z:original={n:z.read(n) for n in z.namelist()}
    with ZipFile(candidate) as z:parts={n:z.read(n) for n in z.namelist()}
    charts=sorted(n for n in parts if '/charts/' in n and n.endswith('.xml') and '/_rels/' not in n)
    records=[]
    for name in charts:
        old=ET.fromstring(original[name]);new=ET.fromstring(parts[name]);old_rel=ET.fromstring(original[chart_rels(name)])
        ext=old.find('c:externalData',NS);identity=ext.attrib[f'{{{R}}}id']
        link=next(r for r in old_rel if r.attrib['Id']==identity)
        workbook=posixpath.normpath(posixpath.join(posixpath.dirname(name),link.attrib['Target']))
        data=original[workbook]
        changed=read_cache(old)!=read_cache(new)
        if changed:data=update_workbook(data,new)
        parts[workbook]=data
        rel_path=chart_rels(name)
        rel=ET.fromstring(parts[rel_path]) if rel_path in parts else ET.Element(f'{{{P}}}Relationships')
        workbook_id='rIdRecoveredSourceWorkbook'
        if any(r.attrib['Id']==workbook_id for r in rel):raise ValueError('Relationship ID collision')
        ET.SubElement(rel,f'{{{P}}}Relationship',{'Id':workbook_id,'Type':link.attrib['Type'],'Target':posixpath.relpath(workbook,posixpath.dirname(name))})
        ext=new.find('c:externalData',NS)
        if ext is None:ext=ET.SubElement(new,f'{{{C}}}externalData')
        ext.set(f'{{{R}}}id',workbook_id)
        parts[name]=xml(new);parts[rel_path]=xml(rel)
        records.append(dict(chart=name,workbook=workbook,literal_cells_updated=changed,source_workbook_sha256=sha256(original[workbook]).hexdigest(),output_workbook_sha256=sha256(data).hexdigest(),source_cell_formulas_replaced=False))
    types=ET.fromstring(parts['[Content_Types].xml'])
    if not any(n.attrib.get('Extension')=='xlsx' for n in types):ET.SubElement(types,f'{{{T}}}Default',{'Extension':'xlsx','ContentType':'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'})
    ET.register_namespace('',T)
    parts['[Content_Types].xml']=xml(types)
    with ZipFile(output,'w',ZIP_DEFLATED) as z:
        for name,content in parts.items():z.writestr(name,content)
    receipt.write_text(json.dumps(dict(status='restored_verified_source_literal_workbooks',source_sha256=sha256(source.read_bytes()).hexdigest(),input_sha256=sha256(candidate.read_bytes()).hexdigest(),output_sha256=sha256(output.read_bytes()).hexdigest(),charts=records),ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','candidate','output','receipt']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();repair(a.source,a.candidate,a.output,a.receipt)
if __name__=='__main__':main()
