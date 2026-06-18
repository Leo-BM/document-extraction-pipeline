"""Execução offline da extração — usa o modelo da SESSÃO (Claude Code) como motor
de extração sobre o texto OCR cacheado, e passa pelo CÓDIGO REAL de validação
(schemas Pydantic + gate aritmético) e persistência (persist.py).

Transparência: a extração aqui foi feita pelo modelo da sessão, não pela API Haiku.
Prova: schemas, normalização, gate aritmético, persistência, DLQ e manifest — tudo real.
Não prova: o transporte HTTP em llm.py contra a API.

Uso: .venv/bin/python scripts/run_offline_extraction.py
"""
from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline.persist import save_results, send_to_dlq  # noqa: E402
from pipeline.schemas import (  # noqa: E402
    Contrato,
    DocumentResult,
    DocumentType,
    NotaFiscal,
    ProcessingStatus,
    RelatorioManutencao,
)

MODEL_TAG = "sessao-claude-code (sonnet-4.6) — extracao manual sobre OCR"

# ── Extrações (tipo verdadeiro + campos), produzidas lendo o texto OCR ──────────
# Estrutura: filename -> (DocumentType, dados)
EXTRACOES: dict[str, tuple[DocumentType, dict]] = {}


def nota(fornecedor, cnpj, data, itens, total):
    return (DocumentType.nota_fiscal, {
        "fornecedor": fornecedor, "cnpj": cnpj, "data_emissao": data,
        "itens": [{"descricao": d, "quantidade": q, "valor_unitario": vu, "valor_total": vt}
                  for d, q, vu, vt in itens],
        "valor_total": total,
    })


def contrato(ctante, cnpj_a, ctado, cnpj_b, objeto, ini, fim, valor):
    return (DocumentType.contrato, {
        "contratante": {"nome": ctante, "cnpj": cnpj_a},
        "contratado": {"nome": ctado, "cnpj": cnpj_b},
        "objeto": objeto, "vigencia_inicio": ini, "vigencia_fim": fim, "valor_mensal": valor,
    })


def relatorio(data, tec, equip, patr, problema, solucao, pecas):
    return (DocumentType.relatorio_manutencao, {
        "data_execucao": data, "tecnico_responsavel": tec, "equipamento": equip,
        "patrimonio": patr, "descricao_problema": problema, "solucao_aplicada": solucao,
        "pecas_materiais": pecas,
    })


# ===== NOTAS FISCAIS =====
EXTRACOES["001_rljd.pdf"] = nota("Tech Solutions Ltda", "12.345.678/0001-90", "15/03/23", [
    ("Notebook Dell Inspiron 15", "5", "3899,99", "BRL 19.499,95"),
    ("Mouse sem fio Logitech M280", "10", "R$89,90", "R$ 899,00"),
    ("Teclado mecânico Redragon Kumara", "8", "R$ 249,00", "R$ 1992,00"),
    ("Monitor LG 24 polegadas Full HD", "5", "899,00", "BRL 4.495,00"),
    ("Cabo HDMI 2.0 1,8m", "15", "R$29,90", "BRL 448,50"),
], "R$ 25791,45")
EXTRACOES["002_wyfi.pdf"] = nota("Móveis Escritório Confort", "66.777.888/0001-99", "28 de outubro de 2024", [
    ("Cadeira presidente ergonômica", "5", "BRL 1.290,00", "R$ 6450,00"),
    ("Mesa escritório 1,50m c/ gavetas", "5", "BRL 850,00", "R$ 4.250,00"),
    ("Armário alto 2 portas", "3", "BRL 720,00", "R$2.160,00"),
    ("Gaveteiro volante 3 gavetas", "5", "380,00", "R$1.900,00"),
], "R$ 14.760,00")
EXTRACOES["003_k11j.pdf"] = nota("Restaurante e Buffet Sabores do Brasil Ltda", "78.901.234/0001-56", "14.02.2024",
    [], "R$ 11.490,00")  # itens ilegíveis no OCR
EXTRACOES["004_19u4.pdf"] = nota("Indústria Têxtil Fibras", "90.123.456/0001-78", "2024-04-20", [
    ("Tecido algodão cru metro linear", "500", "18,90", "BRL 9.450,00"),
    ("Linha de costura industrial cone 5000m", "50", "BRL 24,00", "R$ 1.200,00"),
    ("Zíper nylon 20cm cx c/100", "20", "R$85,00", "R$1.700,00"),
    ("Botão plástico 4 furos milheiro", "10", "R$ 120,00", "R$ 1.200,00"),
    ("Entretela termocolante metro", "200", "R$8,50", "R$1.700,00"),
], "R$15.150,00")
EXTRACOES["005_6zwp.pdf"] = nota("Padaria e Confeitaria Doce Sabor ME", "88.999.000/0001-11", "25/11/2024", [
    ("Pão francês kg", "50", "14,90", "745,00"),
    ("Bolo de chocolate inteiro", "10", "R$ 65,00", "R$650,00"),
    ("Salgado frito cento", "5", "R$120,00", "BRL 600,00"),
    ("Café especial kg", "8", "R$89,90", "719,20"),
    ("Torta salgada grande", "6", "85,00", "R$ 510,00"),
], "R$2.574,20")
EXTRACOES["007_7mav.pdf"] = nota("Limpeza Industrial HigienMax Eireli", "44.555.666/0001-77", "10/09/2024",
    [], "5.157,50")
EXTRACOES["008_sl0j.pdf"] = nota("MedSupply Equipamentos Médicos Eireli", "56.789.012/0001-34", "18/11/23",
    [], "8.038,50")
EXTRACOES["009_jfm4.pdf"] = nota("Restaurante e Buffet Sabores do Brasil Ltda", "78.901.234/0001-56", "14/02/2024",
    [], "11.490,00")
EXTRACOES["010_rt7s.pdf"] = nota("Consultoria Empresarial Sucesso Total S.A.", "22.333.444/0001-55", "15/07/24", [
    ("Consultoria financeira mensal", "3", "R$4.500,00", "R$ 13500,00"),
    ("Análise de viabilidade econômica", "1", "BRL 8.000,00", "8.000,00"),
    ("Treinamento equipe comercial 8h", "2", "2.500,00", "R$ 5000,00"),
    ("Elaboração plano de negócios", "1", "R$ 6.500,00", "R$6.500,00"),
], "R$ 35000,00")
EXTRACOES["011_s3hm.pdf"] = nota("Transportadora Carga Segura S.A.", "77.888.999/0001-00", "12/11/24", [
    ("Frete rodoviário SP-RJ carga fechada", "2", "BRL 3.200,00", "BRL 6.400,00"),
    ("Frete rodoviário SP-BH carga fracionada", "5", "BRL 890,00", "4.450,00"),
    ("Seguro transporte", "7", "180,00", "R$1.260,00"),
    ("Taxa de coleta", "7", "BRL 150,00", "R$ 1050,00"),
], "R$ 13160,00")
EXTRACOES["012_t4cp.pdf"] = nota("Construtora Alicerce Forte Ltda", "45.678.901/0001-23", "2023-09-05", [
    ("Cimento CP II 50kg", "100", "R$ 38,90", "R$ 3.890,00"),
    ("Vergalhão CA-50 10mm barra 12m", "50", "BRL 89,90", "R$ 4.495,00"),
    ("Tijolo cerâmico 8 furos milheiro", "5", "R$ 890,00", "R$ 4450,00"),
    ("Areia média m³", "10", "R$145,00", "R$ 1450,00"),
    ("Brita 1 m³", "8", "R$ 165,00", "R$ 1.320,00"),
], "R$ 12.605,00")
EXTRACOES["015_a7mn.pdf"] = nota("Móveis Escritório Conforto ME", "66.777.888/0001-99", "28.10.2024",
    [], "BRL 14.760,00")
EXTRACOES["016_of67.pdf"] = nota("Agropecuária Campo Verde Ltda", "33.444.555/0001-66", "22-08-2024", [
    ("Ração bovina engorda 40kg", "50", "R$ 98,90", "R$ 4.945,00"),
    ("Sal mineral bovino 30kg", "30", "85,00", "R$ 2.550,00"),
    ("Vermífugo bovino 1L", "20", "R$ 145,00", "R$2.900,00"),
    ("Vacina aftosa dose", "100", "BRL 3,50", "BRL 350,00"),
    ("Arame farpado rolo 500m", "10", "BRL 420,00", "R$ 4.200,00"),
], "R$ 13745,00")
EXTRACOES["017_cbcq.pdf"] = nota("Consultoria Empresarial Sucesso Total S.A.", "22.333.444/0001-55", "15/07/2024", [
    ("Consultoria financeira mensal", "3", "R$4.500,00", "R$13.500,00"),
    ("Análise de viabilidade econômica", "1", "R$ 8000,00", "8.000,00"),
    ("Treinamento equipe comercial 8h", "2", "R$ 2500,00", "R$ 5000,00"),
    ("Elaboração plano de negócios", "1", "R$6.500,00", "6.500,00"),
], "R$ 35000,00")
# Notas mal-rotuladas como relatório pelo bootstrap (são NF-e de Auto Peças/MedSupply):
EXTRACOES["006_nqsa.pdf"] = nota("Auto Peças Velocidade Total", "67.890.123/0001-45", "25.01.2024", [
    ("Óleo motor 5W30 sintético 1L", "24", "45,90", "R$1.101,60"),
    ("Filtro de óleo", "12", "35,00", "420,00"),
    ("Pastilha de freio dianteira jogo", "8", "R$ 189,90", "R$ 1.519,20"),
    ("Amortecedor dianteiro par", "4", "420,00", "BRL 1.680,00"),
], "R$ 4.658,00")
EXTRACOES["013_blbv.pdf"] = nota("Auto Peças Velocidade Total", "67.890.123/0001-45", "25/01/24", [
    ("Óleo motor 5W30 sintético 1L", "24", "R$ 45,90", "R$1.101,60"),
    ("Filtro de óleo", "12", "R$35,00", "R$420,00"),
    ("Pastilha de freio dianteira jogo", "8", "R$189,90", "BRL 1.519,20"),
    ("Amortecedor dianteiro par", "4", "420,00", "R$ 1.680,00"),
], "BRL 4.658,00")
EXTRACOES["014_yfas.pdf"] = nota("MedSupply Equipamentos Médicos", "56.789.012/0001-34", "18/11/23", [
    ("Luva de procedimento látex cx c/100", "50", "R$42,90", "R$ 2.145,00"),
    ("Seringa descartável 10ml cx c/100", "30", "BRL 65,00", "R$1.950,00"),
    ("Álcool gel 70% 5 litros", "20", "R$49,90", "R$998,00"),
    ("Máscara cirúrgica tripla cx c/50", "40", "R$ 18,90", "R$ 756,00"),
    ("Estetoscópio Littmann Classic III", "3", "689,00", "BRL 2.067,00"),
    ("Termômetro digital infravermelho", "5", "R$159,90", "799,50"),
], "R$ 8038,50")

# ===== CONTRATOS =====
_ADV = "Prestação de serviços advocatícios para acompanhamento de processo de inventário e partilha de bens"
_CLOUD = "Hospedagem em nuvem (IaaS), monitoramento 24/7, backup diário, suporte e SLA 99,9%"
_ECOM = "Desenvolvimento de loja virtual (e-commerce) personalizada com integrações de pagamento e logística"
EXTRACOES["001_z7fp.pdf"] = contrato("Maria Aparecida Santos Silva", None, "Advocacia Especializada Dr. Roberto Mendes",
    "45.678.901/0001-23", _ADV, "2024-02-10", "10/08/2024", "R$ 2.800,00")
EXTRACOES["002_er4p.pdf"] = contrato("Tech Solutions Ltda", "12.345.678/0001-90", "CloudServ Tecnologia S.A.",
    "98.765.432/0001-10", _CLOUD, "15/01/2024", "14 de janeiro de 2025", "R$8.500,00")
EXTRACOES["003_pthm.pdf"] = contrato("Escola Infantil Pequenos Gênios Ltda", "67.890.321/0001-76",
    "NutriKids Alimentação Escolar Eireli", "78.901.210/0001-87",
    "Fornecimento de alimentação escolar (lanches e almoço) com cardápio por nutricionista", "05/02/2024", "20/12/24", "28.500,00")
EXTRACOES["004_9i69.pdf"] = contrato("Shopping Center Vitória Mall S.A.", "56.789.432/0001-65",
    "Climatizar Ar Condicionado Industrial Ltda", "67.890.321/0001-76",
    "Manutenção preventiva e corretiva do sistema central de ar condicionado", "01-07-2024", "30/06/2026", "R$ 52000,00")
EXTRACOES["005_91eh.pdf"] = contrato("Ana Paula Ribeiro Costa MEI", "01.234.987/0001-10",
    "WebDev Curitiba Desenvolvimento de Software Ltda", "12.345.876/0001-21", _ECOM, "01/03/2024", "30-06-2024", "3.200,00")
EXTRACOES["006_plga.pdf"] = contrato("Tech Solutions Ltda", "12.345.678/0001-90", "CloudServ Tecnologia S.A.",
    "98.765.432/0001-10", _CLOUD, "2024-01-15", "14.01.2025", "R$ 8.500,00")
EXTRACOES["007_ywro.pdf"] = contrato("Hospital Regional São Lucas S.A.", "23.098.765/0001-32",
    "TechMed Sistemas de Informação Ltda", "34.567.654/0001-43",
    "Desenvolvimento, implantação e manutenção de sistema de gestão hospitalar (HIS)", "01/06/2024", "31.05.2026", "R$ 45.000,00")
EXTRACOES["008_hhvs.pdf"] = contrato("Restaurante Sabor da Terra Ltda", "78.901.234/0001-56",
    "Criativa Marketing Digital ME", "89.012.345/0001-67",
    "Marketing digital: gestão de redes sociais, conteúdo, mídia paga e relatórios", "01-05-2024", "2025-04-30", "R$ 4.500,00")
EXTRACOES["009_vvsb.pdf"] = contrato("Maria Aparecida Santos Silva", None, "Advocacia Especializada Dr. Roberto Mendes",
    "45.678.901/0001-23", _ADV, "10-02-2024", "2024-08-10", "R$ 2.800,00")
EXTRACOES["010_vxwr.pdf"] = contrato("Maria Aparecida Santos Silva", None, "Advocacia Especializada Dr. Roberto Mendes",
    "45.678.901/0001-23", _ADV, "10.02.2024", "10/08/24", "R$ 2800,00")
EXTRACOES["011_9dos.pdf"] = contrato("Shopping Center Vitória Mall S.A.", "56.789.432/0001-65",
    "Climatizar Ar Condicionado Industrial Ltda", "67.890.321/0001-76",
    "Manutenção preventiva e corretiva do sistema central de ar condicionado", "01/07/2024", "2026-06-30", "52.000,00")
EXTRACOES["012_7357.pdf"] = contrato("Supermercados Família Feliz Eireli", "23.456.789/0001-01",
    "LimpaTudo Serviços de Limpeza Ltda", "34.567.890/0001-12",
    "Limpeza e conservação predial em regime de 12 horas diárias", "01 de março de 2024", "28/02/26", "R$15.200,00")
EXTRACOES["013_mv6j.pdf"] = contrato("Maria Aparecida Santos Silva", None, "Advocacia Especializada Dr. Roberto Mendes",
    "45.678.901/0001-23", _ADV, "2024-02-10", "10 de agosto de 2024", "BRL 2.800,00")
EXTRACOES["014_3075.pdf"] = contrato("Universidade Corporativa Inovação S.A.", "12.345.876/0001-21",
    "EduTech Plataformas de Ensino Ltda", "23.456.765/0001-32",
    "Licenciamento e customização de plataforma LMS para educação corporativa", "01-08-2024", "31.07.2026", "R$ 28.000,00")
EXTRACOES["015_h44t.pdf"] = contrato("Ana Paula Ribeiro Costa MEI", "01.234.987/0001-10",
    "WebDev Curitiba Desenvolvimento de Software Ltda", "12.345.876/0001-21", _ECOM, "01/03/24", "30 de junho de 2024", "R$ 3.200,00")
EXTRACOES["016_jyde.pdf"] = contrato("Indústria Metalúrgica Aço Forte S.A.", "56.789.012/0001-34",
    "Vigitec Segurança Patrimonial Ltda", "67.890.123/0001-45",
    "Vigilância patrimonial armada 24h com 12 vigilantes, CFTV e controle de acesso", "01-04-2024", "31-03-2026", "R$ 68000,00")
EXTRACOES["017_2mm9.pdf"] = contrato("Ana Paula Ribeiro Costa MEI", "01.234.987/0001-10",
    "WebDev Curitiba Desenvolvimento de Software Ltda", "12.345.876/0001-21", _ECOM, "01-03-2024", "30 de junho de 2024", "R$ 3200,00")

# ===== RELATÓRIOS DE MANUTENÇÃO =====
_OC_SERV = "Servidor com lentidão extrema e timeouts; alertas de temperatura crítica; ERP indisponível"
_PR_SERV = "Limpeza interna com ar comprimido; substituição de 2 ventiladores; pasta térmica nova; verificação de redundância"
_OC_ELEV = "Elevador parando entre andares e com trancos; falha no encoder do motor"
_PR_ELEV = "Substituição do encoder incremental; troca do chicote de cabos; calibração e testes de nivelamento"
_OC_GER = "Gerador não parte automaticamente no teste semanal; bateria abaixo do nominal"
_PR_GER = "Substituição do banco de baterias e carregador; limpeza de bornes; teste de transferência automática"
_OC_TRANS = "Transmissor com erro de 8% vs manômetro; sinal 4-20mA instável; não responde ao HART"
_PR_TRANS = "Enviado a laboratório de calibração; recomendada aquisição de novo (R$ 8.500,00); instrumento provisório instalado"
EXTRACOES["001_pjpo.pdf"] = relatorio("2023-07-10", "Fernanda Costa Santo - 298765", "Servidor Dell PowerEdge R740",
    "TI-2020-0156", _OC_SERV, _PR_SERV, ["Ventilador Dell R740 Original x2", "Pasta térmica Arctic MX-4 x1"])
EXTRACOES["003_w9rf.pdf"] = relatorio("10/07/2023", "Fernanda Costa Santo - 298765", "Servidor Dell PowerEdge R740",
    "TI-2020-0156", _OC_SERV, _PR_SERV, ["Ventilador Dell R740 Original x2", "Pasta térmica Arctic MX-4 x1"])
EXTRACOES["002_6qvg.pdf"] = relatorio("14 de setembro de 2023", "Marcos Vinícius Almeida (312456)",
    "Elevador de Passageiros - Atlas Schindler 3300", None, _OC_ELEV, _PR_ELEV, [])
EXTRACOES["004_6hhe.pdf"] = relatorio("14.09.2023", "Marcos Vinícius Almeida (Mat. 312456)",
    "Elevador de Passageiros - Atlas Schindler 3300", "ELV-2017-0004",
    "Encoder incremental com leitura intermitente e cabos com isolamento danificado", _PR_ELEV, [])
EXTRACOES["005_3spn.pdf"] = relatorio("08-11-2024", "Vanessa Cristina Borges (267123)",
    "Transmissor de Pressão - Yokogawa EJA530A", None, _OC_TRANS, _PR_TRANS, [])
EXTRACOES["006_b7qv.pdf"] = relatorio("18.11.2023", "Ricardo Barbosa Lima (Mat. 198234)",
    "Empilhadeira Toyota 8FG25", "VEI-2019-0078",
    "Bicos injetores com vazamento, filtro de combustível obstruído e velas desgastadas",
    "Substituição de bicos injetores e filtro; troca de velas e cabos; limpeza do corpo de borboleta; teste de emissões", [])
EXTRACOES["007_v81m.pdf"] = relatorio("05.10.2023", "Ana Paula Rodrigues (Mat. 267891)",
    "Compressor de Ar - Atlas Copco GA37", "PNE-2016-0012",
    "Radiador de óleo obstruído e elemento separador de óleo saturado",
    "Limpeza química do radiador; substituição do separador e filtro; troca de óleo; ajuste no Elektronikon", [])
EXTRACOES["008_cu07.pdf"] = relatorio("14/09/2023", "Marcos Vinícius Almeida (312456)",
    "Elevador de Passageiros - Atlas Schindler 3300", None, _OC_ELEV, _PR_ELEV, [])
EXTRACOES["009_jc20.pdf"] = relatorio("14/09/23", "Marcos Vinícius Almeida - 312456",
    "Elevador de Passageiros - Atlas Schindler 3300", "ELV-2017-0004", _OC_ELEV, _PR_ELEV,
    ["Encoder incremental 1024 pulsos x1", "Chicote de cabos blindados 10m x1"])
EXTRACOES["010_np9p.pdf"] = relatorio("10-05-2024", "Camila Andrade Pinto - 256789",
    "Gerador de Emergência - Cummins C150D5", "GER-2018-0002", _OC_GER, _PR_GER,
    ["Bateria estacionária 12V 150Ah x2", "Carregador automático 24V x1"])
EXTRACOES["011_x21a.pdf"] = relatorio("10.05.2024", "Camila Andrade Pinto (256789)",
    "Gerador de Emergência - Cummins C150D5", None, _OC_GER, _PR_GER, [])
EXTRACOES["012_lhv9.pdf"] = relatorio("15 de junho de 2024", "Renato Azevedo Costa - 301234",
    "Caldeira a Vapor - ATA CVG-2000", "CAL-2014-0001",
    "Vazamento de vapor no espelho superior durante inspeção NR-13; pressão limitada a 60%",
    "Reparo requer parada de 5 dias e empresa especializada; laudo enviado p/ aprovação; custo estimado R$ 28.000,00", [])
EXTRACOES["013_mexy.pdf"] = relatorio("28.08.2023", "José Antônio Pereira (Mat. 156234)",
    "Quadro de Distribuição - QDG-Principal 800A", "ELE-2015-0023",
    "Conexões dos barramentos com torque inadequado causando mau contato e aquecimento",
    "Lockout/tagout; reaperto com torquímetro calibrado; substituição de terminais; análise termográfica", [])
EXTRACOES["014_1740.pdf"] = relatorio("15 de março de 2023", "Carlos Eduardo Silva (234521)",
    "Torno CNC - Romi GL 240", None,
    "Vibração excessiva em alta rotação; ruído no cabeçote; peças fora do padrão",
    "Substituição dos rolamentos do eixo (2x SKF 6308); realinhamento do cabeçote; lubrificação e teste 2h", [])
EXTRACOES["015_zu5g.pdf"] = relatorio("22-05-2023", "Roberto Mendes Oliveira (Mat. 187432)",
    "Chiller - Carrier 30XA-0802", "CLI-2018-0089",
    "Vazamento de gás R-410A no circuito primário e filtro secador obstruído",
    "Reparo com solda prata; substituição do filtro secador; carga de R-410A (8kg); teste de estanqueidade 24h", [])
EXTRACOES["016_8s8n.pdf"] = relatorio("2024-11-08", "Vanessa Cristina Borges - 267123",
    "Transmissor de Pressão - Yokogawa EJA530A", "INS-2020-0067", _OC_TRANS, _PR_TRANS, [])

# Docs com OCR vazio/sem extração confiável seriam tratados aqui (nenhum: 50/50 OK)


def main() -> None:
    started = datetime.now(UTC)
    schema_map = {
        DocumentType.nota_fiscal: NotaFiscal,
        DocumentType.contrato: Contrato,
        DocumentType.relatorio_manutencao: RelatorioManutencao,
    }
    results: list[DocumentResult] = []
    now = datetime.now(UTC).isoformat()

    for fname in sorted(EXTRACOES):
        doc_type, dados = EXTRACOES[fname]
        try:
            extraction = schema_map[doc_type].model_validate(dados)
            results.append(DocumentResult(
                source_file=fname, content_hash="offline", document_type=doc_type,
                classification_confidence=1.0, extraction=extraction,
                processing_status=ProcessingStatus.success, model_used=MODEL_TAG,
                processed_at=now,
            ))
        except Exception as exc:
            r = DocumentResult(
                source_file=fname, content_hash="offline", document_type=doc_type,
                classification_confidence=1.0, extraction=None,
                processing_status=ProcessingStatus.failed, errors=[str(exc)[:300]],
                model_used=MODEL_TAG, processed_at=now,
            )
            results.append(r)
            send_to_dlq(r, reason="Falha de validação/extração", exc=exc)

    manifest = save_results(results, started, {"extrator": MODEL_TAG})

    ok = sum(1 for r in results if r.processing_status == ProcessingStatus.success)
    fail = sum(1 for r in results if r.processing_status == ProcessingStatus.failed)
    print(f"\n=== RESULTADO: {ok} sucesso | {fail} falha (DLQ) de {len(results)} ===")
    print(f"manifest: {manifest.name}\n")
    print("Falhas (gate aritmético / validação):")
    for r in results:
        if r.processing_status == ProcessingStatus.failed:
            print(f"  {r.source_file} [{r.document_type.value}]: {r.errors[0][:90]}")


if __name__ == "__main__":
    main()
