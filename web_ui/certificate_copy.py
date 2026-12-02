"""Bilingual display text for the public certificate detail."""


_LABELS = {
    "home": ("Trang chủ DeepTrace", "DeepTrace home"),
    "directory": ("Kho chứng thư giám định", "Public forensic certificates"),
    "heading": ("Chứng thư giám định {modality}", "{modality} forensic certificate"),
    "summary": ("Tóm tắt giám định", "Forensic summary"),
    "id": ("Mã chứng thư", "Certificate ID"),
    "media": ("Loại phương tiện", "Media type"),
    "timestamp": ("Mốc thời gian (UTC)", "Timestamp (UTC)"),
    "risk": ("Điểm rủi ro tổng hợp", "Composite risk score"),
    "verification": ("Trạng thái xác minh", "Verification status"),
    "verified": ("Đã xác minh", "Verified"),
    "hash": ("Mã băm SHA-256", "SHA-256 media hash"),
    "source": ("Liên kết nguồn", "Source link"),
    "xai": ("Giải trình mô hình", "Model explanation"),
    "council": ("Tổng hợp hội đồng thẩm định", "Review council synthesis"),
    "original": ("Nội dung gốc của hồ sơ", "Original record text"),
    "search_title": ("Tra cứu chứng thư khác", "Find another certificate"),
    "placeholder": ("Mã chứng thư hoặc SHA-256", "Certificate ID or SHA-256"),
    "search": ("Tra cứu", "Search"),
    "related": ("Chứng thư liên quan", "Related certificates"),
    "standard": ("Tiêu chuẩn", "Standard"),
    "json": ("Tải chứng thư JSON", "Download certificate JSON"),
    "sitemap": ("Sơ đồ trang", "Sitemap"),
    "product": ("Hệ thống giám định deepfake đa phương thức", "Multimodal deepfake forensics"),
    "language": ("Ngôn ngữ", "Language"),
    "breadcrumb": ("Đường dẫn điều hướng", "Breadcrumb"),
}


def certificate_copy(lang, modality):
    index = int(lang == "en")
    return {key: labels[index].format(modality=modality) for key, labels in _LABELS.items()}
